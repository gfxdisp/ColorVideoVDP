# Command-line interface for ColorVideoVDP.

import sys
import os.path
import csv
import argparse
import logging
import glob
import ffmpeg
import numpy as np
import torch
import imageio.v2 as imageio
import inspect
import traceback

from pycvvdp.vq_metric import vq_metric_dict

import shlex

import pycvvdp.utils as utils
from pycvvdp.vq_exception import vq_exception
from pycvvdp.display_model import vvdp_display_photometry, vvdp_display_geometry
from pycvvdp.dump_channels import DumpChannels
from pycvvdp.video_source_file import video_source_temp_resample_file, video_source_file
from pycvvdp.chroma_upsampling import CHROMA_420_SAMPLE_LOC_TYPES, CHROMA_UPSAMPLING_METHODS, DEFAULT_CHROMA_420_SAMPLE_LOC_TYPE, DEFAULT_CHROMA_UPSAMPLING

# import all modules with `register_metric()`
import pycvvdp.cvvdp_metric  # noqa: F401
import pycvvdp.cvvdp_ml_metric  # noqa: F401
import pycvvdp.dm_preview_metric  # noqa: F401
import pycvvdp.psnr_metric  # noqa: F401
import pycvvdp.vq_metric  # noqa: F401


def expand_wildcards(filestrs):
    if not isinstance(filestrs, list):
        return [ filestrs ]
    files = []
    for filestr in filestrs:
        if "*" in filestr:
            curlist = sorted( glob.glob(filestr) )
            files = files + curlist
        else:
            files.append(filestr)
    return files

# Save a numpy array as a video
def np2vid(np_srgb, vidfile, fps, verbose=False):

    N, H, W, C = np_srgb.shape
    if C == 1:
        np_srgb = np.concatenate([np_srgb]*3, -1)
    process = (
        ffmpeg
            .input('pipe:', format='rawvideo', pix_fmt='rgb24', s='{}x{}'.format(W, H), r=fps)
            #.output(vidfile, format='mp4', **{ "v:q": "10" } )
            .output(vidfile, format='mp4', **{ "c:v": "mpeg4", "qscale:v": "3" } )  # mpeg4 codec is always bundled with ffmpeg so it should work
            .overwrite_output()
            .global_args( '-hide_banner')
            .global_args( '-loglevel', 'info' if verbose else 'quiet')
            .run_async(pipe_stdin=True)
    )
    for fid in range(N):
        process.stdin.write(
                (np.clip(np_srgb[fid,...], 0.0, 1.0) * 255.0)
                .astype(np.uint8)
                .tobytes()
        )
    process.stdin.close()
    process.wait()

# Save a numpy array as an image
def np2img(np_srgb, imgfile):

    N, H, W, C = np_srgb.shape
    if C == 1:
        np_srgb = np.concatenate([np_srgb]*3, -1)

    if N>1:
        raise vq_exception("Expecting an image, found video")

    imageio.imwrite( imgfile, (np.clip(np_srgb,0.0,1.0)[0,...]*255.0).astype(np.uint8) )

# -----------------------------------
# Command-line Arguments
# -----------------------------------

# The version of the metric, as stored in the default parameter file (not affected by --config-paths)
def get_version():
    param_file = os.path.join(os.path.dirname(__file__), "vvdp_data", "cvvdp_parameters.json")
    return utils.json2dict(param_file)["version"]

def parse_args(arg_list=None):

    available_metrics = [mm.replace('_', '-') for mm in vq_metric_dict.keys()] # Use dash in metric names

    parser = argparse.ArgumentParser(description="Evaluate ColorVideoVDP on a set of videos")
    parser.add_argument("-t", "--test", type=str, nargs='+', required = False, help="list of test images/videos")
    parser.add_argument("-r", "--ref", type=str, nargs='+', required = False, help="list of reference images/videos")
    parser.add_argument("--device", type=str,  default='auto', help="select which PyTorch device to use. Pick from ['cpu', 'mps', 'cuda', 'cuda:0', 'cuda:1', ...]")
    parser.add_argument("--heatmap", type=str, default="none", help="type of difference map (none, raw, threshold, supra-threshold).")
    parser.add_argument("-g", "--distogram", type=float, default=-1, const=None, nargs='?', help="generate a distogram that visualizes the differences per-channel and per frame. The optional floating point parameter is the maximum JOD value to use in the visualization (default: the largest difference in any channel).")
    parser.add_argument("-x", "--features", action='store_true', default=False, help="generate JSON files with extracted features. Useful for retraining the metric.")
    parser.add_argument("-o", "--output-dir", type=str, default=None, help="in which directory heatmaps and feature files should be stored (the default is the current directory)")
    parser.add_argument("--result", type=str, default=None, help="write metric prediction results to a CSV file passed as an argument.")
    parser.add_argument("-c", "--config-paths", type=str, nargs='+', default=[], help="One or more paths to configuration files or directories. The main configurations files are `display_models.json`, `color_spaces.json` and `cvvdp_parameters.json`. The file name must start as the name of the original config file.")
    parser.add_argument("-d", "--display", type=str, nargs='+', default=["standard_4k"], help="one or two display names, e.g. 'HTC Vive', or ? to print the list of models. If two are given, the first is used for the test and the second for the reference.")
    parser.add_argument("--source-colorspace", type=str, nargs='+', default=None, help="one or two colour space names from color_spaces.json (e.g. sRGB, BT.709, BT.2020, BT.2020-PQ, BT.709-linear) or 'auto'. Overrides the \"colorspace\" field of the display model(s). If two are given, the first is used for the test and the second for the reference content.")
    parser.add_argument("--frames", type=str, default=None, help='Range of frames specified as first:step:last, first:last, or first: (Matlab notation). Frames are counted from 0 and the last frame is included. Works with videos (including .yuv files) and image frames, but not with --temp-resample. When the last frame is not given, at most frame 10000 is used.')
    parser.add_argument("-n", "--nframes", type=int, default=-1, help="[Depreciated, use --frames instead] The number of video frames you want to compare")
    parser.add_argument("--count-frames", action='store_true', default=False, help="Use accurate method to count frames in a video. Slower but accurate. Use if you see frame read errors.")
    parser.add_argument("-f", "--full-screen-resize", choices=['bilinear', 'bicubic', 'nearest', 'area', 'none'], default=None, help="Both test and reference videos will be resized to match the full resolution of the display (works with videos and images). Overrides \"full_screen_resize\" of the display model; pass 'none' to disable the resizing set in the display model.")
    parser.add_argument("-m", "--metric", choices=available_metrics, nargs='+', default=['cvvdp'], help='Select which metric(s) to run')
    parser.add_argument("--spatial-padding", choices=['symmetric', 'zero', 'valid'], default=None, help='How to pad the video beyond the image frame (for the spatial decomposition). "symmetric" - mirror-like reflection. "valid" - crop the pixels for which spatial filters cannot be applied; "zero" - set the pixels outside the frame to 0. The metric default is used when unspecified.')
    parser.add_argument("--temp-padding", choices=['replicate', 'symmetric', 'valid'], default='replicate', help='How to pad the video in the time domain (for the temporal filters). "replicate" - repeat the first frame. "symmetric" - mirror the first frames. "valid" - no padding: the first frames (the temporal filter length - 1) only initialise the filter, and the quality, heatmap and distogram are computed for the remaining frames.')
    parser.add_argument("--pix-per-deg", type=float, default=None, help='Overwrite display geometry and use the provided pixels per degree value.')
    parser.add_argument("--fps", type=float, default=None, help='Frames per second. It will overwrite frame rate stored in the video file. Required when passing an array of image files.')
    parser.add_argument("--gpu-mem", type=float, default=None, help='How much GPU memory can we use in GB. Use if CUDA reports out of mem errors, or you want to run multiple instances at the same time.')
    parser.add_argument("--block-frames", type=int, default=None, help='How many video frames to process at once. Selected automatically when unspecified (recommended). Larger blocks may be faster on GPUs, but need more memory.')
    parser.add_argument("-q", "--quiet", action='store_true', default=False, help="Do not print any information but the final JOD value. Warning message will be still printed.")
    parser.add_argument("-v", "--verbose", action='store_true', default=False, help="Print out extra information.")
    parser.add_argument("--debug", action='store_true', default=False, help="Prints full stack trace when error is encountered.")
    parser.add_argument("--ffmpeg-cc", action='store_true', default=False, help="Use ffmpeg for upsampling and color conversion. Use custom pytorch code by default (faster and less memory).")
    parser.add_argument("--chroma-upsampling", choices=CHROMA_UPSAMPLING_METHODS, default=DEFAULT_CHROMA_UPSAMPLING, help=f"Filter used to upsample 4:2:0 and 4:2:2 chroma to 4:4:4 (default: {DEFAULT_CHROMA_UPSAMPLING}). Ignored with --ffmpeg-cc.")
    parser.add_argument("--chroma-420-sample-loc-type", choices=['auto']+[str(t) for t in CHROMA_420_SAMPLE_LOC_TYPES], default='auto', help=f"4:2:0 chroma sample location type (H.273 / ISO/IEC 23091-2 Subclause 8.7 Chroma420SampleLocType, 0-5). 'auto' uses the 'chroma_location' of the video stream, or {DEFAULT_CHROMA_420_SAMPLE_LOC_TYPE} (the H.264/HEVC default) when the stream does not say. Use 1 for JPEG/MPEG-1 style (centred) content. 4:2:2 chroma is always co-sited with the even luma columns. Ignored with --ffmpeg-cc.")
    parser.add_argument("--temp-resample", type=float, nargs="?", default=-1, const=0, help="Resample test and reference video to a common frame rate. Allows to compare videos of different frame rates. An optional argument - the maximum frame rate used when resampling.")
    parser.add_argument("-i", "--interactive", action='store_true', default=False, help="Run in an interactive mode, in which command line arguments are provided to the standard input, line by line. Saves on start-up time when running a large number of comparisons.")
    parser.add_argument("--dump-channels", nargs='+', choices=['temporal', 'lpyr', 'difference'], default=None, help="Output video/images with intermediate processing stages (for debugging and visualization).")
    parser.add_argument("--version", action='version', version=f"ColorVideoVDP v{get_version()}", help="Print the version of ColorVideoVDP and exit.")

    if arg_list is not None:
        args = parser.parse_args(arg_list)
    else:
        args = parser.parse_args()

    if len(args.display) not in (1, 2):
        parser.error("--display/-d accepts either one or two values.")

    return args

# Return the display model(s) `display_photometry` with the colour space(s) replaced by `colorspaces` (a list of one or two names)
def override_source_colorspace(display_photometry, colorspaces, config_paths):
    if len(colorspaces) > 2:
        raise vq_exception( "Pass one or two colour spaces with --source-colorspace (for the test and the reference content)." )
    colorspaces_file = utils.config_files.find( "color_spaces.json", config_paths )
    available = utils.json2dict(colorspaces_file).keys()
    for cs in colorspaces:
        if cs != 'auto' and cs not in available:
            raise vq_exception( f"Unknown colour space '{cs}' passed with --source-colorspace. The colour spaces in '{colorspaces_file}' are: {', '.join(available)}, or 'auto'." )
    cs_test, cs_ref = (colorspaces[0], colorspaces[-1])
    dm_test, dm_ref = display_photometry if isinstance(display_photometry, tuple) else (display_photometry, display_photometry)
    if cs_test == cs_ref and dm_test is dm_ref:
        return dm_test.with_colorspace(cs_test)
    return (dm_test.with_colorspace(cs_test), dm_ref.with_colorspace(cs_ref))

def run_on_args(args):
    if args.quiet:
        log_level = logging.ERROR
    else:
        log_level = logging.DEBUG if args.verbose else logging.INFO

    logging.basicConfig(format='[%(levelname)s] %(message)s', level=log_level)

    args.metric = [mm.replace('-', '_') for mm in args.metric] # We need underscore for class names

    if args.verbose:
        import platform
        logging.debug( f'Platform: {platform.platform()}' )

    if args.display[0] == "?":
        pycvvdp.vvdp_display_photometry.list_displays(args.config_paths)
        return

    if args.test is None or args.ref is None:
        logging.error( "Paths to both test and reference content needs to be specified.")
        return

    # Range of frames to process
    frame_range = None
    if not args.frames is None:
        ss = args.frames.split(':')
        if len(ss) == 3:
            sn = [0, 1, 10000] # default values
        else:
            sn = [0, 10000]
        for kk in range(len(ss)):
            if ss[kk].isnumeric():
                sn[kk] = int(ss[kk])
        if len(ss) == 3:
            frame_range = range(sn[0],(sn[2]+1),sn[1])
        elif len(ss) <= 2:
            frame_range = range(sn[0],(sn[1]+1))

        if args.temp_resample>=0:
            logging.error( "--frames cannot be used with --temp-resample." )
            sys.exit(1)


    device = utils.get_best_device(args.device)

    logging.info("Running on device: " + str(device))

    heatmap_types = ["raw", "threshold", "supra-threshold"]

    if args.heatmap == "none":
        args.heatmap = None

    if args.heatmap:
        if not args.heatmap in heatmap_types:
            raise vq_exception( 'The recognized heatmap types are: "none", "raw", "threshold" and "supra-threshold"' )

        do_heatmap = True
    else:
        do_heatmap = False

    # Check for valid resizing methods
    #if args.gpu_decode:
        # Doc: https://pytorch.org/docs/stable/generated/torch.nn.functional.interpolate.html
        #valid_methods = ['nearest', 'bilinear', 'bicubic', 'area', 'nearest-exact']
    #else:
        # Doc: https://ffmpeg.org/ffmpeg-scaler.html
        #valid_methods = ['fast_bilinear', 'bilinear', 'bicubic', 'experimental', 'neighbor', 'area', 'bicublin', 'gauss', 'lanczos', 'spline']
    #if args.full_screen_size not in valid_methods:
    #    logging.error(f'The resizing method supplied is invalid. Please pick from {valid_methods}.')
    #    sys.exit()

    args.test = expand_wildcards(args.test)
    args.ref = expand_wildcards(args.ref)

    N_test = len(args.test)
    N_ref = len(args.ref)

    # Raise vq_exception rather than exit, so that the interactive mode can continue with the next line
    if N_test==0:
        raise vq_exception( "No test images/videos found." )

    if N_ref==0:
        raise vq_exception( "No reference images/videos found." )

    if N_test != N_ref and N_test != 1 and N_ref != 1:
        raise vq_exception( "Pass the same number of reference and test sources, or a single reference (to be used with all test sources), or a single test (to be used with all reference sources)." )

    metrics = []
    if len(args.display) == 2: # Separate photometry for the test and reference displays
        display_photometry = (pycvvdp.vvdp_display_photometry.load(args.display[0], config_paths=args.config_paths), pycvvdp.vvdp_display_photometry.load(args.display[1], config_paths=args.config_paths))
    else:
        display_photometry = pycvvdp.vvdp_display_photometry.load(args.display[0], config_paths=args.config_paths)

    if args.source_colorspace:
        display_photometry = override_source_colorspace(display_photometry, args.source_colorspace, args.config_paths)

    if args.pix_per_deg is None:
        display_geometry = pycvvdp.vvdp_display_geometry.load(args.display[0], config_paths=args.config_paths)
    else:
        display_geometry = vvdp_display_geometry( [1024, 1024], ppd=args.pix_per_deg )

    out_dir = "." if args.output_dir is None else args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    if args.dump_channels:
        dump_channels = DumpChannels( dump_temp_ch=("temporal" in args.dump_channels), dump_lpyr=("lpyr" in args.dump_channels), dump_diff=("difference" in args.dump_channels), output_dir=args.output_dir )
    else:
        dump_channels = None

    for mm in args.metric:
        if not mm in vq_metric_dict:
            raise vq_exception( f"Unknown metric {mm}")
        metric_class = vq_metric_dict[mm]

        # The code below will figure out and pass only the parameters that a metric needs
        constructor_args = inspect.getfullargspec(metric_class.__init__)[0]
        all_bases = list(metric_class.__bases__)
        for bc in all_bases:
            constructor_args.extend( inspect.getfullargspec(bc.__init__)[0] )
            all_bases.extend( list(bc.__bases__) )

        met_args = {}
        if 'display_photometry' in constructor_args:
            met_args['display_photometry'] = display_photometry
        if 'display_geometry' in constructor_args:
            met_args['display_geometry'] = display_geometry
        if 'device' in constructor_args:
            met_args['device'] = device
        if 'heatmap' in constructor_args:
            met_args['heatmap'] = args.heatmap
        if 'temp_padding' in constructor_args:
            met_args['temp_padding'] = args.temp_padding        
        if 'spatial_padding' in constructor_args:
            met_args['spatial_padding'] = args.spatial_padding        
        if 'config_paths' in constructor_args:
            met_args['config_paths'] = args.config_paths
        if 'gpu_mem' in constructor_args:
            met_args['gpu_mem'] = args.gpu_mem
        if 'block_frames' in constructor_args:
            met_args['block_frames'] = args.block_frames
        if 'dump_channels' in constructor_args:
            met_args['dump_channels'] = dump_channels
        if 'quiet' in constructor_args:
            met_args['quiet'] = args.quiet
        fv = metric_class(**met_args)
        fv.train(False)
        metrics.append( fv )

        info_str = metrics[-1].get_info_string()
        if not info_str is None:
            logging.info( 'When reporting metric results, please include the following information:' )
            logging.info( info_str )

    # The results are written with the csv module, so that file names containing commas or quotes are escaped.
    # Each row is appended (and the file closed) as soon as it is computed, so partial results are kept if a later comparison fails.
    if not args.result is None:
        with open( args.result, "w", newline='' ) as res_fh:
            csv.writer(res_fh).writerow( ['test', 'reference'] + [mm.short_name() for mm in metrics] )


    # --full-screen-resize takes precedence over "full_screen_resize" of the display model
    if args.full_screen_resize is not None:
        full_screen_resize = None if args.full_screen_resize == 'none' else args.full_screen_resize
    else:
        full_screen_resize = getattr(display_geometry, 'full_screen_resize', None)

    for kk in range( max(N_test, N_ref) ): # For each test and reference pair
        test_file = args.test[min(kk,N_test-1)]
        ref_file = args.ref[min(kk,N_ref-1)]
        res_row = [test_file, ref_file]
        logging.info(f"Predicting the quality of '{test_file}' compared to '{ref_file}'")
        for mm in metrics:
            preload = False

            nframes = -2 if args.count_frames else args.nframes

            with torch.no_grad():

                if args.temp_resample>=0:
                    vs = video_source_temp_resample_file( test_file, ref_file,
                                                max_fps=(args.temp_resample if args.temp_resample>0 else None),
                                                display_photometry=display_photometry,
                                                config_paths=args.config_paths,
                                                full_screen_resize=full_screen_resize,
                                                resize_resolution=display_geometry.resolution,
                                                frames=nframes,
                                                ffmpeg_cc=args.ffmpeg_cc,
                                                verbose=args.verbose,
                                                chroma_upsampling=args.chroma_upsampling,
                                                chroma_420_sample_loc_type=args.chroma_420_sample_loc_type )
                else:
                    vs = video_source_file( test_file, ref_file,
                                                display_photometry=display_photometry,
                                                config_paths=args.config_paths,
                                                full_screen_resize=full_screen_resize,
                                                resize_resolution=display_geometry.resolution,
                                                frames=nframes,
                                                fps=args.fps,
                                                frame_range=frame_range,
                                                preload=preload,
                                                ffmpeg_cc=args.ffmpeg_cc,
                                                verbose=args.verbose,
                                                chroma_upsampling=args.chroma_upsampling,
                                                chroma_420_sample_loc_type=args.chroma_420_sample_loc_type )

                base, ext = os.path.splitext(os.path.basename(test_file))
                base_fname = os.path.join(out_dir, base)
                mm.set_base_fname(base_fname)

                predict_args = inspect.getfullargspec(mm.__class__.predict_video_source)[0]
                if 'heatmap_file' in predict_args and do_heatmap:
                    height, width, N_frames = vs.get_video_size()
                    is_image = N_frames==1
                    heatmap_ext = 'png' if is_image else 'mp4'
                    heatmap_file = os.path.join(out_dir, base + "_heatmap." + heatmap_ext)
                    logging.info(f"Writing {args.heatmap} heatmap to '{heatmap_file}'...")

                    Q_pred, stats = mm.predict_video_source(vs, heatmap_file=heatmap_file)
                else:
                    Q_pred, stats = mm.predict_video_source(vs)
                Q_pred_scalar = Q_pred.item()
                if args.quiet:
                    print( "{Q:0.4f}".format(Q=Q_pred_scalar) )
                else:
                    units_str = f" [{mm.quality_unit()}]"
                    print( "{met_name}={Q:0.4f}{units}".format(met_name=mm.short_name(), Q=Q_pred_scalar, units=units_str) )
                res_row.append( Q_pred_scalar )


                if args.features and not stats is None:
                    dest_name = os.path.join(out_dir, base + "_fmap.json")
                    logging.info("Writing feature map '" + dest_name + "' ...")
                    mm.write_features_to_json(stats, dest_name)

                if args.distogram != -1:
                    dest_name = os.path.join(out_dir, base + "_distogram.png")
                    logging.info("Writing distogram '" + dest_name + "' ...")
                    jod_max = args.distogram
                    mm.export_distogram( stats, dest_name, jod_max=jod_max )

                del stats

        if not args.result is None:
            with open( args.result, "a", newline='' ) as res_fh:
                csv.writer(res_fh).writerow( res_row )

    #     del test_vid
    #     torch.cuda.empty_cache()

def main():
    args = parse_args()

    if args.interactive:
        #print( "Running in an interactive mode" )
        while True:
            line = sys.stdin.readline()
            if not line:
                break

            # An error in one line should not end the interactive session
            try:
                line_args = parse_args(shlex.split(line))
            except SystemExit: # argparse exits on invalid arguments (it has already printed the error)
                continue
            try:
                run_on_args(line_args)
            except vq_exception as ex:
                logging.error( str(ex) )
                if line_args.debug:
                    traceback.print_exc()
    else:
        try:
            run_on_args(args)
        except vq_exception as ex:
            logging.error( str(ex) )
            if args.debug:
                traceback.print_exc()
            sys.exit(1) # Non-zero exit code, so that scripts can detect the error

if __name__ == '__main__':
    main()
