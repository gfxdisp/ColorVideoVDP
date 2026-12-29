# Classes for reading images or videos from files so that they can be passed to ColorVideoVDP frame-by-frame

import os.path
# from turtle import color
import imageio.v2 as io
import numpy as np
from torch import Tensor
import torch
import ffmpeg
import re
import math
import threading
import queue

import scipy.io as sio

import logging
from pycvvdp.vq_exception import vq_exception

logger = logging.getLogger(__name__)
from pycvvdp.video_source import (
    video_source_dm, video_source_array, numpy2torch_frame, video_source, reshuffle_dims, fit_resize_resolution, clip_frame_range)
from pycvvdp.video_source_yuv import video_reader_yuv
from pycvvdp.chroma_upsampling import upsample_chroma, resolve_chroma_420_sample_loc_type, DEFAULT_CHROMA_UPSAMPLING

try:
    # This may fail if OpenEXR is not installed. To install,
    # ubuntu: sudo apt install libopenexr-dev
    # mac: brew install openexr
    import pyexr
    pyexr_imported = True
except ImportError:
    # Imageio's imread is unreliable for OpenEXR images
    # See https://github.com/imageio/imageio/issues/517
    pyexr_imported = False

# Load an image (SDR or HDR) into Numpy array
def load_image_as_array(imgfile):
    if not os.path.isfile(imgfile):
        msg = f"File '{imgfile}' not found"
        logger.error( msg )
        raise FileNotFoundError( msg )

    ext = os.path.splitext(imgfile)[1].lower()
    if ext == '.exr':
        if not pyexr_imported:
            logging.error( "pyexr is needed to read OpenEXR files. Please follow the instruction in README.md to install it." )
            raise vq_exception( "pyexr missing" )
        precisions = pyexr.open(imgfile).precisions
        assert precisions.count(precisions[0]) == len(precisions), 'All channels must have same precision'
        img = pyexr.read(imgfile, precision=precisions[0])
    else:
        # 16-bit PNG not supported by default
        lib = 'PNG-FI' if ext == '.png' else None
        try:
            img = io.imread(imgfile, format=lib)
        except RuntimeError as e:
            # Download the FreeImage library only if that is what is missing (not for any other error, e.g. a corrupted file)
            if 'freeimage' not in str(e).lower():
                raise
            logging.warning('The FreeImage library (needed by imageio to read 16-bit PNG files) not found. Downloading it with imageio.plugins.freeimage.download()')
            import imageio
            imageio.plugins.freeimage.download()
            img = io.imread(imgfile, format=lib)

    if img.ndim==3 and img.shape[2]>3:
        logging.warning(f'Input image {imgfile} has more than 3 channels (alpha?). Ignoring the extra channels.')
        img = img[:,:,:3]

    # Expand the tensor to [H,W,1] if we have a one-channel image
    if img.ndim==2:
        img = img[:,:,np.newaxis]

    return img


'''
Read frames from ffmpeg's pipe in a background thread, so that video decoding overlaps with
the metric computation. Without it, ffmpeg cannot decode ahead because the OS pipe buffer
is much smaller than a frame. The function must not hold a reference to the video_reader
so that the reader can still be garbage-collected (and its ffmpeg process killed).
An empty buffer is put into the queue when the end of the stream is reached.
'''
def _prefetch_frames(stream, frame_bytes, frame_queue, stop_event):

    def put(item):
        while not stop_event.is_set():
            try:
                frame_queue.put(item, timeout=0.1)
                return
            except queue.Full:
                pass

    try:
        while not stop_event.is_set():
            # A new buffer for each frame, as the frames are kept in the queue. A bytearray
            # (unlike bytes) makes the numpy array writable, so it can be wrapped by a tensor without a copy
            buf = bytearray(frame_bytes)
            view = memoryview(buf)
            n_read = 0
            while n_read < frame_bytes:
                n = stream.readinto(view[n_read:])
                if not n:
                    break
                n_read += n
            if n_read < frame_bytes:  # End of the stream (a partial frame is discarded)
                break
            put(buf)
    except (ValueError, OSError):  # The pipe was closed
        pass
    put(bytearray())


class video_reader:

    prefetch_frames = 4  # How many frames to decode ahead

    def __init__(self, vidfile, frames=-1, resize_fn=None, resize_height=-1, resize_width=-1, verbose=False, chroma_upsampling=DEFAULT_CHROMA_UPSAMPLING, chroma_420_sample_loc_type='auto', preserve_aspect_ratio=False, frame_range=None):

        self._frame_queue = None
        self.frame_range = frame_range
        self._eof = False

        if not os.path.isfile(vidfile):
            raise vq_exception("File \"" + vidfile + "\" not found")

        try:
            # Counting frames is much slower, but more accurate
            do_count_frames = vidfile.lower().endswith('.y4m') or frames==-2

            if do_count_frames:
                probe = ffmpeg.probe(vidfile, count_frames=None)
            else:
                probe = ffmpeg.probe(vidfile)
        except Exception:
            raise vq_exception("ffmpeg failed to open file \"" + vidfile + "\"")

        # select the first video stream
        video_stream = next((stream for stream in probe['streams'] if stream['codec_type'] == 'video'), None)

        self.fname = vidfile
        self.width = int(video_stream['width'])
        self.src_width = self.width
        self.height = int(video_stream['height'])
        self.src_height = self.height
        self.color_space = video_stream['color_space'] if ('color_space' in video_stream) else 'unknown'
        self.color_transfer = video_stream['color_transfer'] if ('color_transfer' in video_stream) else 'unknown'
        self.color_primaries = video_stream.get('color_primaries', 'unknown')
        self.in_pix_fmt = video_stream['pix_fmt']
        self.chroma_upsampling = chroma_upsampling
        self.chroma_location = video_stream.get('chroma_location', 'unspecified')
        self.chroma_420_sample_loc_type = resolve_chroma_420_sample_loc_type(chroma_420_sample_loc_type, self.chroma_location)

        avg_fps_num, avg_fps_denom = [float(x) for x in video_stream['r_frame_rate'].split("/")]
        self.avg_fps = avg_fps_num/avg_fps_denom

        if 'nb_read_frames' in video_stream:
            frames_in_vstream = int(video_stream['nb_read_frames'])
        elif 'nb_frames' in video_stream:
            frames_in_vstream = int(video_stream['nb_frames'])
        else:
            # Metadata may not contain total number of frames - this is the case of some VP9 videos
            if 'tags' in video_stream and 'DURATION' in video_stream['tags']:
                duration_text = video_stream['tags']['DURATION']
                hrs, mins, secs = map(float, duration_text.split(':'))
                duration = (hrs * 60 + mins) * 60 + secs
                frames_in_vstream = int(np.floor(duration * self.avg_fps))
            else:
                frames_in_vstream = -1 # Unspecified number of frames

        # Select a range of frames (--frames). The selection is done with an ffmpeg filter in _apply_frame_range()
        if self.frame_range is not None:
            if frames_in_vstream != -1:
                self.frame_range = clip_frame_range(self.frame_range, frames_in_vstream, vidfile)
            frames_in_vstream = len(self.frame_range) # Upper bound if the number of frames is unknown

        if frames<0:
            self.frames = frames_in_vstream
        else:
            self.frames = frames if frames_in_vstream==-1 else min( frames_in_vstream, frames ) # Use at most as many frames as passed in "frames" argument

        # Reduce the resize resolution so that the aspect ratio of the video is preserved
        if resize_fn is not None and preserve_aspect_ratio:
            resize_width, resize_height = fit_resize_resolution(self.src_width, self.src_height, (resize_width, resize_height), vidfile)

        self._setup_ffmpeg(vidfile, resize_fn, resize_height, resize_width, verbose)
        self.curr_frame = -1

    def _setup_ffmpeg(self, vidfile, resize_fn, resize_height, resize_width, verbose):
        if any(f'p{bit_depth}' in self.in_pix_fmt for bit_depth in [10, 12, 14, 16]): # >8 bit
            out_pix_fmt = 'rgb48le'
            self.bpp = 6 # bytes per pixel
            self.dtype = np.uint16
        else:
            out_pix_fmt='rgb24' # 8 bit
            self.bpp = 3 # bytes per pixel
            self.dtype = np.uint8

        stream = self._apply_frame_range(ffmpeg.input(vidfile))
        if (resize_fn is not None) and (resize_width!=self.width or resize_height!=self.height):
            resize_mode = resize_fn if resize_fn != 'nearest' else 'neighbor'
            stream = ffmpeg.filter(stream, 'scale', resize_width, resize_height, flags=resize_mode)
            self.width = resize_width
            self.height = resize_height
        if resize_fn is not None:
            self.resize_width = resize_width
            self.resize_height = resize_height

        self.frame_bytes = int(self.width * self.height * self.bpp)

        log_level = 'info' if verbose else 'quiet'
        stream = ffmpeg.output(stream, 'pipe:', format='rawvideo', pix_fmt=out_pix_fmt).global_args( '-loglevel', log_level )
        #.global_args('-hwaccel', 'cuda', '-hwaccel_output_format', 'cuda') - no effect on decoding speed
        self.process = ffmpeg.run_async(stream, pipe_stdout=True)

    # Add ffmpeg filters that select the frames from self.frame_range (first:step:last)
    def _apply_frame_range(self, stream):
        fr = self.frame_range
        if fr is None:
            return stream
        # trim also stops decoding after the last selected frame
        stream = ffmpeg.filter(stream, 'trim', start_frame=fr.start, end_frame=fr[-1]+1)
        if fr.step > 1:
            stream = ffmpeg.filter(stream, 'select', f'not(mod(n,{fr.step}))')
        # Renumber timestamps so that the (constant frame rate) rawvideo output does not duplicate frames to fill the gaps
        stream = ffmpeg.filter(stream, 'setpts', 'N/FRAME_RATE/TB')
        return stream

    # Started on the first read, as subclasses may change frame_bytes after _setup_ffmpeg
    def _start_prefetch(self):
        self._frame_queue = queue.Queue(maxsize=self.prefetch_frames)
        self._stop_prefetch = threading.Event()
        self._prefetch_thread = threading.Thread(target=_prefetch_frames, daemon=True,
            args=(self.process.stdout, self.frame_bytes, self._frame_queue, self._stop_prefetch))
        self._prefetch_thread.start()

    def get_frame(self):
        if self._eof:
            return None
        if self._frame_queue is None:
            self._start_prefetch()
        in_bytes = self._frame_queue.get()
        if not in_bytes:
            self._eof = True
            return None
        if self.frames!=-1 and self.curr_frame == self.frames:
            return None
        in_frame = np.frombuffer(in_bytes, self.dtype)
        self.curr_frame += 1
        return in_frame

    def unpack(self, frame_np, device):
        if self.dtype == np.uint8:
            assert frame_np.dtype == np.uint8
            frame_t_hwc = torch.from_numpy(frame_np)
            max_value = 2**8 - 1
            frame_fp32 = frame_t_hwc.to(device).to(torch.float32)
        elif self.dtype == np.uint16:
            max_value = 2**16 - 1
            frame_fp32 = self._npuint16_to_torchfp32(frame_np, device)

        RGB = frame_fp32.reshape(self.height, self.width, 3) / max_value
        return RGB

    # Torch does not natively support uint16. A workaround is to pack uint16 values into int16.
    # This will be efficiently transferred and unpacked on the GPU.
    # logging.info('Test has datatype uint16, packing into int16')
    def _npuint16_to_torchfp32(self, np_x_uint16, device):
        max_value = 2**16 - 1
        assert np_x_uint16.dtype == np.uint16
        np_x_int16 = torch.from_numpy(np_x_uint16.view(np.int16))  # Reinterpret the bits, no copy
        torch_x_int32 = np_x_int16.to(device).to(torch.int32)
        torch_x_uint16 = torch_x_int32 & max_value
        torch_x_fp32 = torch_x_uint16.to(torch.float32)
        return torch_x_fp32

    # Delete or close if program was interrupted
    def __del__(self):
        self.close()

    def close(self):
        if getattr(self, "_frame_queue", None) is not None:
            self._stop_prefetch.set()
        if hasattr(self, "process") and not self.process is None:
            # Kill first, so that a blocked read in the prefetch thread returns before the pipe is closed
            self.process.kill() # We may wait forever if we do not read all the frames
            if getattr(self, "_frame_queue", None) is not None:
                self._prefetch_thread.join(timeout=5)
            self.process.stdout.close()
            self.process = None

    def __enter__(self):
        return self

    def __exit__(self, type, value, tb):
        self.close()


'''
Decode frames to Yuv, perform upsampling and color conversion with pytorch (on the GPU)
'''
class video_reader_yuv_pytorch(video_reader):
    def __init__(self, vidfile, frames=-1, resize_fn=None, resize_height=-1, resize_width=-1, verbose=False, chroma_upsampling=DEFAULT_CHROMA_UPSAMPLING, chroma_420_sample_loc_type='auto', preserve_aspect_ratio=False, frame_range=None):
        super().__init__(vidfile, frames, resize_fn, resize_height, resize_width, verbose, chroma_upsampling=chroma_upsampling, chroma_420_sample_loc_type=chroma_420_sample_loc_type, preserve_aspect_ratio=preserve_aspect_ratio, frame_range=frame_range)

        y_channel_pixels = int(self.width*self.height)
        self.y_pixels = y_channel_pixels
        self.y_shape = (self.height, self.width)

        if self.chroma_ss == "444":
            self.frame_bytes = y_channel_pixels*3
            self.uv_pixels = y_channel_pixels
            self.uv_shape = self.y_shape
        elif self.chroma_ss == "420":
            # Rounded up, as ffmpeg does for odd resolutions
            self.uv_shape = ((self.y_shape[0]+1)//2, (self.y_shape[1]+1)//2)
            self.uv_pixels = self.uv_shape[0]*self.uv_shape[1]
            self.frame_bytes = y_channel_pixels + 2*self.uv_pixels
        elif self.chroma_ss == "422":
            self.uv_shape = (self.y_shape[0], (self.y_shape[1]+1)//2)
            self.uv_pixels = self.uv_shape[0]*self.uv_shape[1]
            self.frame_bytes = y_channel_pixels + 2*self.uv_pixels
        else:
            raise vq_exception("Unrecognized chroma subsampling.")

        if self.bit_depth > 8:
            self.frame_bytes *= 2

    def _setup_ffmpeg(self, vidfile, resize_fn, resize_height, resize_width, verbose):

        # if not any(f'p{bit_depth}' in self.in_pix_fmt for bit_depth in [10, 12, 14, 16]): # 8 bit
        #     raise RuntimeError('GPU decoding not implemented for bit-depth 8')

        re_grp = re.search(r'p\d+', self.in_pix_fmt)
        self.bit_depth = 8 if re_grp is None else int(re_grp.group().strip('p'))


        self.chroma_ss = self.in_pix_fmt[3:6]
        if not self.chroma_ss in ['444', '420', '422']:
            raise vq_exception(f"GPU-accelerated decoding cannot handle chroma subsampling {self.chroma_ss}. Run with `--ffmpeg-cc` command-line argument.")

        if self.bit_depth>8:
            self.dtype = np.uint16
            out_pix_fmt = f'yuv{self.chroma_ss}p{self.bit_depth}le'
        else:
            self.dtype = np.uint8
            out_pix_fmt = f'yuv{self.chroma_ss}p'

        # Resize later on the GPU
        if resize_fn is not None:
            self.resize_fn = resize_fn
            self.resize_height = resize_height
            self.resize_width = resize_width

        stream = self._apply_frame_range(ffmpeg.input(vidfile))
        log_level = 'info' if verbose else 'quiet'
        stream = ffmpeg.output(stream, 'pipe:', format='rawvideo', pix_fmt=out_pix_fmt).global_args( '-loglevel', log_level )
        self.process = ffmpeg.run_async(stream, pipe_stdout=True)

    def unpack(self, x, device):
        Y = x[:self.y_pixels]
        uv = x[self.y_pixels:].reshape(2, self.uv_pixels)  # u and v planes are adjacent in the buffer, no copy

        Yuv_float = self._fixed2float_upscale(Y, uv, device)

        if self.color_space=='bt2020nc':
            # display-encoded (PQ) BT.2020 RGB image
            ycbcr2rgb = torch.tensor([[1, 0, 1.47460],
                                        [1, -0.16455, -0.57135],
                                        [1, 1.88140, 0]], device=device)
        else:
            # display-encoded BT.709 RGB image
            ycbcr2rgb = torch.tensor([[1, 0, 1.5748],
                                    [1, -0.1873, -0.4681],
                                    [1, 1.8556, 0]], device=device)

        RGB = Yuv_float @ ycbcr2rgb.transpose(1, 0)
        if (hasattr(self, 'resize_fn')) and (self.resize_fn is not None) \
            and (self.height != self.resize_height or self.width != self.resize_width):
            RGB = torch.nn.functional.interpolate(RGB.permute(2,0,1)[None],
                                                  size=(self.resize_height, self.resize_width),
                                                  mode=self.resize_fn)
            RGB = RGB.squeeze().permute(1,2,0)

        return RGB.clip(0, 1)

    def _np_to_torchfp32(self, X, device):
        if X.dtype == np.uint8:
            return torch.from_numpy(X).to(device).to(torch.float32)
        elif X.dtype == np.uint16:
            return self._npuint16_to_torchfp32(X, device)


    def _fixed2float_upscale(self, Y, uv, device):
        offset = 16/219
        weight = 1/(2**(self.bit_depth-8)*219)
        Yuv = torch.empty(self.height, self.width, 3, device=device)

        Y = self._np_to_torchfp32(Y, device)
        Yuv[..., 0] = torch.clip(weight*Y - offset, 0, 1).reshape(self.height, self.width)

        offset = 128/224
        weight = 1/(2**(self.bit_depth-8)*224)

        uv = self._np_to_torchfp32(uv, device)
        uv = torch.clip(weight*uv - offset, -0.5, 0.5).reshape(1, 2, self.uv_shape[0], self.uv_shape[1])

        uv_upscaled = upsample_chroma(uv, self.chroma_ss, method=self.chroma_upsampling, loc_type=self.chroma_420_sample_loc_type,
                                      out_shape=(self.height, self.width)).clamp(-0.5, 0.5)

        # Crop, in case the resolution is odd
        Yuv[...,1:] = uv_upscaled[0,:,:self.height,:self.width].permute(1,2,0)

        return Yuv


# Floor function that should be robust to the floating point precision issues
def safe_floor(x):
    x_f = math.floor(x)
    return x_f if (x-x_f)<(1-1e-6) else x_f+1


# Transfer functions (ffprobe's color_transfer) of SDR video. They are all modelled by the sRGB EOTF, as for the BT.709 colour space.
_SDR_TRANSFER = ['bt709', 'smpte170m', 'bt470bg', 'bt470m', 'bt2020-10', 'bt2020-12', 'iec61966-2-1', 'gamma22']

# Colour primaries (ffprobe's color_primaries) -> the name of the SDR colour space in color_spaces.json
_SDR_COLORSPACE = { 'bt709': 'BT.709', 'bt2020': 'BT.2020', 'smpte170m': 'BT.601-525', 'smpte240m': 'BT.601-525', 'bt470bg': 'BT.601-625', 'smpte432': 'Display P3 Apple' }

def detect_video_colorspace(vidr):
    """
    Return the name of the colour space (from color_spaces.json) of a video, detected from its metadata
    (color_transfer, color_primaries and color_space, as reported by ffprobe). Raise vq_exception if the colour
    space cannot be detected. Used when the display model has "colorspace": "auto".
    """
    unknown = ('unknown', 'unspecified', 'reserved', None, '')
    transfer = getattr(vidr, 'color_transfer', None)
    primaries = getattr(vidr, 'color_primaries', None)
    matrix = getattr(vidr, 'color_space', None)

    if primaries in unknown:
        # Missing primaries: guess them from the matrix coefficients or the transfer function
        if matrix in ('bt2020nc', 'bt2020c') or transfer in ('bt2020-10', 'bt2020-12'):
            primaries = 'bt2020'
        elif matrix == 'bt709' or transfer == 'bt709':
            primaries = 'bt709'

    if transfer in ('smpte2084', 'arib-std-b67'):
        if primaries in unknown or primaries == 'bt2020':
            return 'BT.2020-PQ' if transfer == 'smpte2084' else 'BT.2020-HLG'
    elif transfer in _SDR_TRANSFER:
        if primaries in _SDR_COLORSPACE:
            return _SDR_COLORSPACE[primaries]

    fname = getattr(vidr, 'fname', '')
    raise vq_exception( f"Cannot auto-detect the colour space of '{fname}' (color_transfer: {getattr(vidr, 'color_transfer', None)}, "
                        f"color_primaries: {getattr(vidr, 'color_primaries', None)}, color_space: {matrix}). "
                        "Specify the colour space with --source-colorspace (e.g. --source-colorspace BT.709), or use a display model with an explicit \"colorspace\" instead of \"auto\"." )

# Return the name of the colour space (from color_spaces.json) of an image, based on its file extension
def detect_image_colorspace(fname):
    ext = os.path.splitext(fname)[1].lower()
    return 'BT.709-linear' if ext in ('.exr', '.hdr') else 'sRGB'



'''
Use ffmpeg to read video frames, one by one.
The readers are initialized on the first frame access - this allows to pickle an object before it is used (required by Pytorch Lightning)
'''
class video_source_video_file(video_source_dm):

    def __init__( self, test_fname, reference_fname, display_photometry='sdr_4k_30', config_paths=[], fps=None, frames=-1, full_screen_resize=None, resize_resolution=None, ffmpeg_cc=False, verbose=False, ignore_framerate_mismatch=False, chroma_upsampling=DEFAULT_CHROMA_UPSAMPLING, chroma_420_sample_loc_type='auto', frame_range=None ):

        self.fs_width = -1 if full_screen_resize is None else resize_resolution[0]
        self.fs_height = -1 if full_screen_resize is None else resize_resolution[1]

        if test_fname.endswith('.yuv') and reference_fname.endswith('.yuv'):
            self.reader = video_reader_yuv
        else:
            self.reader = video_reader if ffmpeg_cc else video_reader_yuv_pytorch
        self.reference_vidr = None
        self.reference_fname = reference_fname
        self.test_fname = test_fname
        self.in_frames = frames
        self.frame_range = frame_range # Range of frames to read (--frames), selected with an ffmpeg filter
        self.full_screen_resize = full_screen_resize
        self.resize_resolution = resize_resolution
        self.ffmpeg_cc = ffmpeg_cc
        self.verbose = verbose
        self.tf_warning = False
        self.fps = fps
        self.ignore_framerate_mismatch = ignore_framerate_mismatch
        self.chroma_upsampling = chroma_upsampling
        self.chroma_420_sample_loc_type = chroma_420_sample_loc_type

        super().__init__(display_photometry=display_photometry, config_paths=config_paths)

        # The readers are created lazily, so the check for matching resolutions is done in init_readers()

        # self.last_test_frame = None
        # self.last_reference_frame = None

    def get_frame_count(self):
        self.init_readers()
        return self.frames

    # If the display model has the colour space 'auto', detect it from the metadata of the videos
    def _resolve_auto_colorspace(self):
        # .yuv files have no colour metadata - the colour space falls back to sRGB in apply_dm_and_color_transform()
        if self.has_auto_colorspace() and self.reader is not video_reader_yuv:
            self.resolve_auto_colorspace( lambda is_test: detect_video_colorspace(self.test_vidr if is_test else self.reference_vidr),
                                          self.test_fname, self.reference_fname )

    def set_display_photometry(self, display_photometry, config_paths=[] ):
        super().set_display_photometry(display_photometry, config_paths=config_paths)
        if getattr(self, 'reference_vidr', None) is not None: # The readers are already open, otherwise this is done in init_readers()
            self._resolve_auto_colorspace()

    def init_readers(self):
        if self.reference_vidr is None:
            chroma_args = { 'chroma_upsampling': self.chroma_upsampling, 'chroma_420_sample_loc_type': self.chroma_420_sample_loc_type }
            # The reference is resized to fit the display while preserving its aspect ratio; the test video is then resized to the same resolution
            self.reference_vidr = self.reader(self.reference_fname, self.in_frames, resize_fn=self.full_screen_resize, resize_width=self.fs_width, resize_height=self.fs_height, verbose=self.verbose, preserve_aspect_ratio=True, frame_range=self.frame_range, **chroma_args)
            if self.full_screen_resize is not None:
                self.fs_width, self.fs_height = self.reference_vidr.resize_width, self.reference_vidr.resize_height
                self.resize_resolution = (self.fs_width, self.fs_height)
            self.test_vidr = self.reader(self.test_fname, self.in_frames, resize_fn=self.full_screen_resize, resize_width=self.fs_width, resize_height=self.fs_height, verbose=self.verbose, frame_range=self.frame_range, **chroma_args)
            if self.full_screen_resize is not None:
                t_ar = self.test_vidr.src_width / self.test_vidr.src_height
                r_ar = self.reference_vidr.src_width / self.reference_vidr.src_height
                if abs(t_ar - r_ar) > 0.01 * r_ar:
                    logging.warning( f"The aspect ratio of the test video ({self.test_vidr.src_width}x{self.test_vidr.src_height}) differs from that of the reference video ({self.reference_vidr.src_width}x{self.reference_vidr.src_height}). The test video is stretched to {self.fs_width}x{self.fs_height}." )

            if self.test_vidr.frames == -1 and self.reference_vidr.frames == -1:
                logging.error( "Neither test nor reference video contains meta-data with the number of frames. You need to pass '--count-frames' or specify it with '--nframes' argument." )
                raise vq_exception("Unknown number of frames")

            if not self.ignore_framerate_mismatch: # We cannot use the logic below if we have fps mismatch. video_source_temp_resample_file will handle that.
                if self.test_vidr.frames == -1:
                    self.frames = self.reference_vidr.frames
                elif self.reference_vidr.frames == -1:
                    self.frames = self.test_vidr.frames
                else:
                    self.frames = min(self.test_vidr.frames,self.reference_vidr.frames)
                    if self.test_vidr.frames != self.reference_vidr.frames:
                        logging.warning( f"Test and reference videos contain different number of frames ({self.test_vidr.frames} and {self.reference_vidr.frames}). Comparing {self.frames} frames.")

            # self.frames = self.test_vidr.frames if self.in_frames==-1 else self.in_frames

            for vr in [self.test_vidr, self.reference_vidr]:
                if vr == self.test_vidr:
                    logging.debug(f"Test video '{self.test_fname}':")
                else:
                    logging.debug(f"Reference video '{self.reference_fname}':")
                if self.full_screen_resize is None:
                    rs_str = ""
                else:
                    rs_str = f"->[{self.resize_resolution[0]}x{self.resize_resolution[1]}]"
                fr = vr.frame_range if hasattr(vr, 'frame_range') else None
                fr_str = "" if fr is None else f" (selected {fr.start}:{fr.step}:{fr[-1]})"
                if not self.ignore_framerate_mismatch:
                    self.fps = vr.avg_fps if self.fps is None else self.fps
                    logging.debug(f"  [{vr.src_width}x{vr.src_height}]{rs_str}, colorspace: {vr.color_space}, color transfer: {vr.color_transfer}, fps: {self.fps}, pixfmt: {vr.in_pix_fmt}, chroma upsampling: {vr.chroma_upsampling} (chroma_420_sample_loc_type={vr.chroma_420_sample_loc_type}), frames: {self.frames}{fr_str}" )

            # Check whether the dimensions of test and reference video matches. If not, raise an exception.
            # With full-screen resize, both videos are resized to the same resolution, so they can differ.
            if not self.full_screen_resize and (self.test_vidr.src_width != self.reference_vidr.src_width or self.test_vidr.src_height != self.reference_vidr.src_height):
                raise vq_exception( f"Test and reference videos have different resolutions: test is {self.test_vidr.src_width}x{self.test_vidr.src_height}, reference is {self.reference_vidr.src_width}x{self.reference_vidr.src_height}. Pass `--full-screen-resize` to resize both videos to the resolution of the display." )

            if not self.ignore_framerate_mismatch and self.test_vidr.avg_fps != self.reference_vidr.avg_fps:
                raise vq_exception(f"Test and reference videos have different frame rates: test is {self.test_vidr.avg_fps} fps, reference is {self.reference_vidr.avg_fps} fps. Pass `--temp-resample` to resample to a common frame rate." )

            self._resolve_auto_colorspace()

            # dm_photometry is either a single display model or a (test, reference) tuple of display models
            dm_test, dm_ref = self.dm_photometry if isinstance(self.dm_photometry, tuple) else (self.dm_photometry, self.dm_photometry)
            for name, vidr, dm in (("Test", self.test_vidr, dm_test), ("Reference", self.reference_vidr, dm_ref)):
                if vidr.color_transfer=="smpte2084" and dm.EOTF!="PQ":
                    logging.warning( f"{name} video color transfer function ({vidr.color_transfer}) inconsistent with EOTF of the display model ({dm.EOTF})" )


    # Return (height, width, frames) tuple with the resolution and
    # the length of the video clip.
    def get_video_size(self):
        self.init_readers()
        if hasattr(self.test_vidr, 'resize_fn') and self.test_vidr.resize_fn is not None:
            return (self.test_vidr.resize_height, self.test_vidr.resize_width, self.frames )
        else:
            return (self.test_vidr.height, self.test_vidr.width, self.frames )

    # Set how many frames should be decoded ahead, so that the next block of frames is decoded
    # while the metric processes the current one. It must be called before the first frame is read.
    def set_prefetch_frames(self, frames):
        self.init_readers()
        max_prefetch_bytes = 1e9 # Limit the memory used for the prefetched frames (per video)
        for vr in (self.test_vidr, self.reference_vidr):
            frame_bytes = getattr(vr, 'frame_bytes', None)
            if frame_bytes is None: # This reader does not prefetch frames
                continue
            vr.prefetch_frames = max(video_reader.prefetch_frames, min(frames, int(max_prefetch_bytes // frame_bytes)))

    # Return the frame rate of the video
    def get_frames_per_second(self) -> int:
        self.init_readers()
        return self.fps

    # Get a test (reference) video frames as a single-precision luminance map
    # scaled in absolute units of cd/m^2. 'frame' is the frame index,
    # starting from 0. 
    def get_test_frame( self, frame_idx, device, colorspace="Y" ) -> Tensor:
        self.init_readers()
        #print( f"{self.test_fname} - {self.fs_width}x{self.fs_height}" )
        # if not self.last_test_frame is None and frame == self.last_test_frame[0]:
        #     return self.last_test_frame[1]
        L = self._get_frame( self.test_vidr, frame_idx, device, colorspace, is_test=True )
        # self.last_test_frame = (frame,L)
        return L

    def get_reference_frame( self, frame_idx, device, colorspace="Y" ) -> Tensor:
        self.init_readers()
        # if not self.last_reference_frame is None and frame == self.last_reference_frame[0]:
        #     return self.last_reference_frame[1]
        L = self._get_frame( self.reference_vidr, frame_idx, device, colorspace, is_test=False )
        # self.reference_test_frame = (frame,L)
        return L

    def _get_frame( self, vid_reader, frame, device, colorspace, is_test ):        
        self.init_readers()

        if frame != (vid_reader.curr_frame+1):
            raise vq_exception( 'Video can be currently only read frame-by-frame. Random access not implemented.' )

        frame_np = vid_reader.get_frame()

        if frame_np is None:
            raise vq_exception( f'Could not read frame {frame} of "{vid_reader.fname}". Try passing "--count-frames" or "--nframes".' )

        return self._prepare_frame(frame_np, device, vid_reader.unpack, is_test=is_test, colorspace=colorspace)

    def _prepare_frame( self, frame_np, device, unpack_fn, is_test, colorspace="Y",  ):
        frame_t_hwc = unpack_fn(frame_np, device)
        frame_t = reshuffle_dims( frame_t_hwc, in_dims='HWC', out_dims="BCFHW" )

        I = self.apply_dm_and_color_transform(frame_t, colorspace, is_test)

        return I


'''
This video source will resample the frames over time and can handle test and reference videos that have different frame rates.
It currently handles only constant fps video.
'''
class video_source_temp_resample_file(video_source_video_file):

    max_fps = 166 # upsample to at most this FPS (the default, can be changed with the max_fps argument)

    def __init__( self, test_fname, reference_fname, display_photometry='sdr_4k_30', config_paths=[], frames=-1, full_screen_resize=None, resize_resolution=None, ffmpeg_cc=False, verbose=False, max_fps=None, chroma_upsampling=DEFAULT_CHROMA_UPSAMPLING, chroma_420_sample_loc_type='auto' ):
        if max_fps:
            self.max_fps = max_fps
        super().__init__(test_fname, reference_fname, display_photometry=display_photometry, config_paths=config_paths, frames=frames, full_screen_resize=full_screen_resize,
                         resize_resolution=resize_resolution, ffmpeg_cc=ffmpeg_cc, verbose=verbose, ignore_framerate_mismatch=True,
                         chroma_upsampling=chroma_upsampling, chroma_420_sample_loc_type=chroma_420_sample_loc_type)


        super().init_readers()
        test_fps = self.test_vidr.avg_fps
        ref_fps = self.reference_vidr.avg_fps

        if test_fps > self.max_fps or ref_fps > self.max_fps:
            raise vq_exception( f"Maximum resample fps ({self.max_fps}) is smaller than the fps of the test ({test_fps}) or reference video ({ref_fps}). Increase maximum resample fps, e.g, by passing `--temp-resample {max(test_fps,ref_fps)}`")

        # First check if we can find an integer resampling rate
        if test_fps % 1 == 0 and ref_fps % 1 == 0:
            gcd = math.gcd(int(test_fps),int(ref_fps))
            self.resample_fps = min( test_fps * ref_fps/gcd, self.max_fps )
        else:
            self.resample_fps = self.max_fps

        test_frames_resampled = int( self.test_vidr.frames*self.resample_fps/test_fps )
        ref_frames_resampled = int( self.reference_vidr.frames*self.resample_fps/ref_fps )
        if self.test_vidr.frames==-1:
            frames_resampled = ref_frames_resampled
        elif self.reference_vidr.frames==-1:
            frames_resampled = test_frames_resampled
        else:
            frames_resampled = min( test_frames_resampled, ref_frames_resampled )

        self.frames = frames_resampled if frames<0 else frames

        logger.info( f"Test fps: {test_fps}; reference fps: {ref_fps}. Resampling videos to {self.resample_fps} frames per second. {self.frames} frames will be processed." )
        if test_frames_resampled != ref_frames_resampled:
            logger.warning( f"Test and reference videos contain different number of frames after resampling ({test_frames_resampled} and {ref_frames_resampled}). Comparing {self.frames} frames." )

        self.cache_ind = [-1, -1]
        self.cache_frame = [None, None]

    # Return the frame rate of the video
    def get_frames_per_second(self):
        return self.resample_fps

    def get_video_size(self):
        return super().get_video_size()


    def _get_frame( self, vid_reader, frame_idx, device, colorspace, is_test ):        
        super().init_readers()

        # Frame index after temporal resampling
        resample_frame_idx = int(safe_floor((frame_idx+0.5) * vid_reader.avg_fps/self.resample_fps))

        ce = 0 if vid_reader == self.test_vidr else 1

        if self.cache_ind[ce] == resample_frame_idx:  # if querying the same frame in the source video, return the cache entry
            return self.cache_frame[ce]
        else:
            self.cache_ind[ce] = resample_frame_idx
            self.cache_frame[ce] = super()._get_frame( vid_reader, resample_frame_idx, device=device, colorspace=colorspace, is_test=is_test )
            #self.cache_frame[ce] = self.cache_frame[ce][...,4:-4,4:-4]  # Crop 4 pixels from all the sided because of the dark frame in the test videos
            return self.cache_frame[ce]

    # This is to ensure that the pickled object does not contain non-pickleable VideoReaders
    def __getstate__(self):
        state = self.__dict__.copy()
        state['reference_vidr'] = None  
        state['test_vidr'] = None  
        return state


'''
Load video frame-by-frame from image files. It can also handle single images.
'''
class video_source_image_frames(video_source_dm):

    def __init__( self, test_fname, reference_fname, fps=0, frame_range=None, display_photometry='sdr_4k_30', config_paths=[], full_screen_resize=None, resize_resolution=None, verbose=False ):

        self.in_test_fname = test_fname
        self.in_reference_fname = reference_fname
        super().__init__(display_photometry=display_photometry, config_paths=config_paths)

        if not fps:
            fps = 0
        self.fps = fps
        self.video_size = None
        (self.test_fname, test_has_frame_no) = self.convert_c2python_format_str(test_fname)
        (self.reference_fname, ref_has_frame_no) = self.convert_c2python_format_str(reference_fname)

        # Full-screen resize: both test and reference are resized to resize_resolution (reduced to preserve the aspect ratio)
        self.full_screen_resize = full_screen_resize if full_screen_resize else None
        self.resize_resolution = resize_resolution
        self.out_size = None  # (width, height) after resizing, set in get_video_size()
        self.img_cache = None
        self.ref_img_cache = None

        if test_has_frame_no != ref_has_frame_no:
            logger.error( "Both test and reference names must contain `%0Nd` string to be replaced with a frame number" )
            raise vq_exception( "Incorrect file names" )

        if (fps > 0) != test_has_frame_no:
            logger.error( "A valid frames-per-second number (--fps) must be provided when input are video frames, or fps should be zero for images." )
            raise vq_exception( "Incorrect fps" )

        if fps==0:
            self.N = 1
            self.ff_name = self.test_fname # Name of the first frame
        else:
            # Check how many frames we have
            if not frame_range:
                frame_range = range(0, 10000)

            # last_frame = 0
            frame_count = 0
            for nn in frame_range:
                if os.path.isfile( self.test_fname.format(nn) ) and os.path.isfile( self.reference_fname.format(nn) ):
                    # last_frame = nn
                    frame_count += 1
                else:
                    break

            if frame_count == 0:
                logger.error( f"No frames found for {test_fname} and {reference_fname}" )
                raise vq_exception( "No frames" )

            logger.info( f"{frame_count} frames found" )
            self.N = frame_count
            self.frame_range = frame_range[0:frame_count]
            self.ff_name = self.test_fname.format(self.frame_range[0])


    def set_display_photometry(self, display_photometry, config_paths=[] ):
        super().set_display_photometry(display_photometry, config_paths=config_paths)
        # If the display model has the colour space 'auto', set it from the file extension
        if self.has_auto_colorspace():
            self.resolve_auto_colorspace( lambda is_test: detect_image_colorspace(self.in_test_fname if is_test else self.in_reference_fname),
                                          self.in_test_fname, self.in_reference_fname )

    def convert_c2python_format_str( self, str ):
        if not hasattr( self, 'format_re' ):
            self.format_re = re.compile( r"%(\d)*d" )

        m = self.format_re.search( str )
        if m:
            has_frame_no = True
            (beg, end) = m.span()
            new_str = str[0:beg] + '{:' + str[beg+1:end] + '}' + str[end:]
        else:
            has_frame_no = False
            new_str = str
        return (new_str, has_frame_no)

    def get_frames_per_second(self):
        return self.fps

    # Return a [height width frames] vector with the resolution and
    # the number of frames in the video clip. [height width 1] is
    # returned for an image.
    def get_video_size(self):
        if self.video_size is None:
            # Need to load first image to get the dimensions
            self.img_cache = load_image_as_array(self.ff_name)
            ref_ff_name = self.reference_fname.format(self.frame_range[0]) if self.fps>0 else self.reference_fname
            self.ref_img_cache = load_image_as_array(ref_ff_name)
            ref_h, ref_w = self.ref_img_cache.shape[0:2]
            test_h, test_w = self.img_cache.shape[0:2]
            if self.full_screen_resize is None:
                if (test_w, test_h) != (ref_w, ref_h):
                    raise vq_exception( f"Test and reference images have different resolutions: test '{self.ff_name}' is {test_w}x{test_h}, reference '{ref_ff_name}' is {ref_w}x{ref_h}. Pass `--full-screen-resize` to resize both images to the resolution of the display." )
                self.video_size = (test_h, test_w, self.N)
            else:
                # Fit the reference within resize_resolution, preserving its aspect ratio; the test image is resized to the same resolution
                self.out_size = fit_resize_resolution(ref_w, ref_h, self.resize_resolution, ref_ff_name)
                if abs(test_w/test_h - ref_w/ref_h) > 0.01 * ref_w/ref_h:
                    logging.warning( f"The aspect ratio of the test image ({test_w}x{test_h}) differs from that of the reference image ({ref_w}x{ref_h}). The test image is stretched to {self.out_size[0]}x{self.out_size[1]}." )
                self.video_size = (self.out_size[1], self.out_size[0], self.N)

        return self.video_size

    def get_test_frame( self, frame_idx, device, colorspace="Y" ) -> Tensor:
        if frame_idx==0 and not self.img_cache is None: # Use cache to avoid loading the same image twice
            I = self._get_frame( self.test_fname, frame_idx, device, colorspace, is_test=True, cache_img=self.img_cache )
            self.img_cache = None
            return I
        else:
            return self._get_frame( self.test_fname, frame_idx, device, is_test=True, colorspace=colorspace)

    def get_reference_frame( self, frame, device, colorspace="Y" ) -> Tensor:
        if frame==0 and not self.ref_img_cache is None:
            I = self._get_frame( self.reference_fname, frame, device, colorspace, is_test=True, cache_img=self.ref_img_cache )
            self.ref_img_cache = None
            return I
        else:
            return self._get_frame( self.reference_fname, frame, device, is_test=False, colorspace=colorspace)

    def _get_frame(self, file_name, frame_idx, device, colorspace, is_test, cache_img=None):

        if not cache_img is None:
            img = cache_img
        else:
            if self.fps>0: # video
                frame_num = self.frame_range[frame_idx]
                file_name = file_name.format(frame_num)
            img = load_image_as_array(file_name)

        img_torch = numpy2torch_frame(img, 0, device)

        if self.full_screen_resize is not None:
            if self.out_size is None:
                self.get_video_size()
            out_w, out_h = self.out_size
            if img_torch.shape[-2] != out_h or img_torch.shape[-1] != out_w:
                # Resize display-encoded (or linear for HDR formats) values, before the display model is applied - as for video
                img_torch = torch.nn.functional.interpolate( img_torch[:,:,0], size=(out_h, out_w), mode=self.full_screen_resize ).unsqueeze(2)
                if np.issubdtype(img.dtype, np.integer):
                    img_torch = img_torch.clip(0., 1.)  # Remove the overshoots of bicubic interpolation
                else:
                    img_torch = img_torch.clamp(min=0.) # Floating point (e.g. HDR) images can exceed 1
        else:
            # Frames of an image sequence must all have the resolution of the first test frame
            vid_h, vid_w = self.get_video_size()[0:2]
            if img_torch.shape[-2] != vid_h or img_torch.shape[-1] != vid_w:
                raise vq_exception( f"Image '{file_name}' is {img_torch.shape[-1]}x{img_torch.shape[-2]}, but {vid_w}x{vid_h} is expected (the resolution of the first test frame). Test and reference images must have the same resolution, or pass `--full-screen-resize` to resize them to the resolution of the display." )

        I = self.apply_dm_and_color_transform(img_torch, colorspace, is_test=is_test)
        return I

        # if not full_screen_resize is None:
        #     logging.error("full-screen-resize not implemented for images.")
        #     raise RuntimeError( "Not implemented" )
        # self.vs = video_source_array( img_test, img_reference, 0, dim_order='HWC', display_photometry=display_photometry, config_paths=config_paths )

        # hdr_extensions = [".exr", ".hdr"]
        # if extension in hdr_extensions:
        #     if self.vs.dm_photometry.EOTF != "linear":
        #         logging.warning('Use a display model with linear color space (EOTF="linear") for HDR images. Make sure that the pixel values are absolute.')
        # else:
        #     if self.vs.dm_photometry.EOTF == "linear":
        #         logging.warning('A display model with linear colour space should not be used with display-encoded SDR images.')



'''
The same functionality as video_source_video_file, but preloads all the frames and stores in the CPU memory - allows for random access.
'''
class video_source_video_file_preload(video_source_video_file):
    
    def _get_frame( self, vid_reader, frame, device, colorspace, is_test ):        

        if not hasattr( self, "frame_array_tst" ):

            # Preload on the first frame
            self.frame_array_tst = [None] * self.frames
            for ff in range(self.frames):
                frame_np = self.test_vidr.get_frame()
                self.frame_array_tst[ff] = frame_np
                if ff==0:
                    mb_used = self.frame_array_tst[0].size * self.frame_array_tst[0].itemsize * self.frames * 2 / 1e6
                    logging.debug( f"Allocating {mb_used}MB in the CPU memory to store videos ({self.frames} frames)." )


            self.frame_array_ref = [None] * self.frames
            for ff in range(self.frames):
                frame_np = self.reference_vidr.get_frame()
                self.frame_array_ref[ff] = frame_np


        if vid_reader is self.test_vidr:
            frame_np = self.frame_array_tst[frame]
        else:
            frame_np = self.frame_array_ref[frame]

        if frame_np is None:
            raise vq_exception( 'Could not read frame {}'.format(frame) )

        return self._prepare_frame(frame_np, device, vid_reader.unpack, is_test=is_test, colorspace=colorspace)


'''
Load Matlab's .mat files
'''
class video_source_matlab( video_source_array ):

    def get_content( self, mat_struct ):
        for v_name in mat_struct:
            var = mat_struct[v_name]
            # We need a heuristic here - image needs to have more than 10 pixels - otherwise it is confused with other variables
            if isinstance( var, np.ndarray ) and var.ndim > 1 and var.ndim <= 4 and var.size>10:
                return var.astype(np.single) if var.dtype == np.double else var

        raise vq_exception( 'Cannot find image or video data in the .mat file' )

    def __init__( self, test_fname, reference_fname, fps=None, display_photometry='sdr_4k_30', config_paths=[] ):
        test_mat = sio.loadmat(test_fname)
        ref_mat = sio.loadmat(reference_fname)

        if fps is None:
            # loadmat returns MATLAB scalars as 1x1 arrays. NumPy>=2.5 cannot convert them with float(), hence .item()
            fps = 30 if not 'fps' in test_mat.keys() else float(np.asarray(test_mat['fps']).item())

        test_cnt = self.get_content(test_mat)
        ref_cnt = self.get_content(ref_mat)

        if test_cnt.ndim != ref_cnt.ndim: # or (test_cnt.shape != ref_cnt.shape).any():
            raise vq_exception( 'Matlab matrices must have the same number of dimensions and size.' )

        chn_no=1
        frame_no=1
        if test_cnt.ndim==2:
            dim_order="HW"
        elif test_cnt.ndim==4:
            dim_order="HWCF"
            chn_no=test_cnt.shape[2]
            frame_no=test_cnt.shape[3]
        elif test_cnt.ndim==3 and test_cnt.shape[-1]==3:
            dim_order="HWC"
            chn_no=test_cnt.shape[2]
        else:
            dim_order="HWF"
            frame_no=test_cnt.shape[2]

        logger.debug( f"Loaded matlab matrices: width={ref_cnt.shape[1]} height={ref_cnt.shape[0]} color_channels={chn_no} frames={frame_no} fps={fps}" )

        super().__init__( test_cnt, ref_cnt, fps, dim_order=dim_order, display_photometry=display_photometry, config_paths=config_paths, )


'''
Recognize whether the file is an image of video and wraps an appropriate video_source for the given content.
'''
class video_source_file(video_source):

    # fps==None - auto-detect, fps==0 - image, video otherwise
    def __init__( self, test_fname, reference_fname, display_photometry='sdr_4k_30', config_paths=[], frames=-1, frame_range=None, fps=None, full_screen_resize=None, resize_resolution=None, preload=False, ffmpeg_cc=False, verbose=False, chroma_upsampling=DEFAULT_CHROMA_UPSAMPLING, chroma_420_sample_loc_type='auto' ):
        # these extensions switch mode to images instead
        image_extensions = [".png", ".jpg", ".gif", ".bmp", ".jpeg", ".ppm", ".tiff", ".tif", ".dds", ".exr", ".hdr"]

        # assert os.path.isfile(test_fname), f'Test file does not exists: "{test_fname}"'
        # assert os.path.isfile(reference_fname), f'Reference file does not exists: "{reference_fname}"'

        extension = os.path.splitext(test_fname)[1].lower()

        if extension == '.mat':
            self.vs = video_source_matlab(test_fname, reference_fname, fps=fps, display_photometry=display_photometry, config_paths=config_paths)
        elif extension in image_extensions:
            assert os.path.splitext(reference_fname)[1].lower() in image_extensions, 'Test is an image, but reference is a video'
            self.vs = video_source_image_frames(test_fname, reference_fname, fps=fps, frame_range=frame_range, display_photometry=display_photometry, config_paths=config_paths, full_screen_resize=full_screen_resize, resize_resolution=resize_resolution, verbose=verbose)


            # # if color_space_name=='auto':
            # #     color_space_name='sRGB' # TODO: detect the right colour space
            # img_test = load_image_as_array(test_fname)
            # img_reference = load_image_as_array(reference_fname)
            # if not full_screen_resize is None:
            #     logging.error("full-screen-resize not implemented for images.")
            #     raise RuntimeError( "Not implemented" )
            # self.vs = video_source_array( img_test, img_reference, 0, dim_order='HWC', display_photometry=display_photometry, config_paths=config_paths )

            # hdr_extensions = [".exr", ".hdr"]
            # if extension in hdr_extensions:
            #     if self.vs.dm_photometry.EOTF != "linear":
            #         logging.warning('Use a display model with linear color space (EOTF="linear") for HDR images. Make sure that the pixel values are absolute.')
            # else:
            #     if self.vs.dm_photometry.EOTF == "linear":
            #         logging.warning('A display model with linear colour space should not be used with display-encoded SDR images.')

        else:
            assert os.path.splitext(reference_fname)[1].lower() not in image_extensions, 'Test is a video, but reference is an image'
            vs_class = video_source_video_file_preload if preload else video_source_video_file
            self.vs = vs_class( test_fname, reference_fname,
                                display_photometry=display_photometry,
                                config_paths=config_paths,
                                frames=frames,
                                fps=fps,
                                full_screen_resize=full_screen_resize,
                                resize_resolution=resize_resolution,
                                ffmpeg_cc=ffmpeg_cc,
                                verbose=verbose,
                                chroma_upsampling=chroma_upsampling,
                                chroma_420_sample_loc_type=chroma_420_sample_loc_type,
                                frame_range=frame_range )

    # Return (height, width, frames) tuple with the resolution and
    # the length of the video clip.
    def get_video_size(self):
        return self.vs.get_video_size()

    # Return the frame rate of the video
    def get_frames_per_second(self) -> int:
        return self.vs.get_frames_per_second()

    # Get a pair of test and reference video frames as a single-precision luminance map
    # scaled in absolute units of cd/m^2. 'frame' is the frame index,
    # starting from 0. 
    def get_test_frame( self, frame_idx, device, colorspace="Y" ) -> Tensor:
        return self.vs.get_test_frame( frame_idx, device, colorspace )

    def get_reference_frame( self, frame_idx, device, colorspace="Y" ) -> Tensor:
        return self.vs.get_reference_frame( frame_idx, device, colorspace )

    def set_display_photometry(self, display_photometry, config_paths=[] ):
        self.vs.set_display_photometry(display_photometry, config_paths )