import math
import torch
from torch.utils import checkpoint
from torch import Tensor
from torchvision.transforms import GaussianBlur
import torch.nn.functional as Func
import numpy as np
import os
import json
import logging
from tqdm import tqdm
from datetime import date

try:
    import matplotlib.pyplot as plt
    from matplotlib import ticker
    from matplotlib.colors import Normalize
    has_matplotlib = True
except ImportError:
    has_matplotlib = False

try:
    from pynvml import nvmlInit, nvmlDeviceGetHandleByIndex, nvmlDeviceGetMemoryInfo
    has_nvml = True
except ImportError:
    has_nvml = False

# The largest tensor processed by the metric (R: batch x 8 channels x frames x height x width, float32) must be smaller than 2 GiB.
# Larger tensors exceed 32-bit indices or byte offsets in some PyTorch kernels and BLAS libraries (e.g., hipBLASLt on AMD Instinct GPUs),
# which results in errors or, worse, incorrect results. This limits the number of frames processed in a single block.
MAX_TENSOR_BYTES = 2**31

# The number of pixels (width x height x frames x batch) in a block of frames that is sufficient to fully utilize a GPU.
# Larger blocks do not make processing faster, but they need more memory and reduce the overlap between video decoding and GPU processing.
TARGET_BLOCK_PIXELS = 32e6

from pycvvdp.visualize_diff_map import visualize_diff_map
from pycvvdp.video_source import video_source_array
from pycvvdp.vq_metric import register_metric, vq_metric
from pycvvdp.vq_exception import vq_exception
from pycvvdp.video_writer import VideoWriter, ImageWriter

#from pycvvdp.colorspace import lms2006_to_dkld65

# For debugging only
# from gfxdisp.pfs.pfs_torch import pfs_torch

from pycvvdp.lpyr_dec import lpyr_dec_heatmap, weber_contrast_pyr, log_contrast_pyr
from pycvvdp.interp import interp1dim2

import pycvvdp.utils as utils

from pycvvdp.display_model import vvdp_display_photometry, vvdp_display_geometry
from pycvvdp.csf import castleCSF

# import gc
# def print_large_tensors():
#     print( '---------------' )
#     objs = []
#     for obj in gc.get_objects():
#         try:
#             if torch.is_tensor(obj) or (hasattr(obj, 'data') and torch.is_tensor(obj.data)):
#                 if len(obj.size()) > 0:
#                     mem_used = obj.nelement() * obj.element_size()
#                     if mem_used > 1000:
#                         objs.append( (mem_used, f"{mem_used/1000000000:.2f} GB {type(obj)} {obj.size()}") )
#         except: # (KeyError, AttributeError, RuntimeError):
#             pass
#     objs_sorted = sorted( objs, key=lambda obj: obj[0], reverse=True )
#     for obj in objs_sorted:
#         print( obj[1] )

class SeparableGaussianBlur:
    """
    Compute two sequential orthogonal 1D convolutions.
    Faster than performing one 2D convolution.
    """

    def __init__(self, kernel_size, sigma, device=None, dtype=torch.float32):
        k = int(kernel_size)
        half = (k - 1) * 0.5
        x = torch.linspace(-half, half, k, device=device, dtype=dtype)
        pdf = torch.exp(-0.5 * (x / float(sigma)) ** 2)
        k1d = pdf / pdf.sum()
        self.pad = (k // 2,) * 4  # (left, right, top, bottom)
        self.k_vert = k1d.view(1, 1, k, 1)
        self.k_horiz = k1d.view(1, 1, 1, k)

    def to(self, device):
        self.k_vert = self.k_vert.to(device)
        self.k_horiz = self.k_horiz.to(device)
        return self

    def forward(self, img):  # img: (N, 1, H, W)
        x = Func.pad(img, self.pad, mode="reflect")
        x = Func.conv2d(x, self.k_vert)
        x = Func.conv2d(x, self.k_horiz)
        return x

    __call__ = forward



# A differentiable variant of a power function
def safe_pow( x:Tensor, p ):
    #assert (not x.isnan().any()) and (not x.isinf().any()), "Must not be nan"
    #assert torch.all(x>=0), "Must be positive"

    if True: #isinstance( p, Tensor ) and p.requires_grad:
        # If we need a derivative with respect to p, x must not be 0
        epsilon = torch.as_tensor( 0.00001, device=x.device )
        return (x+epsilon) ** p - epsilon**p
    else:
        return x ** p


# A power function that can handle negative values (by preserving the sign)
def pow_neg( x:Tensor, p ):
    #assert (not x.isnan().any()) and (not x.isinf().any()), "Must not be nan"

    #return torch.tanh(100*x) * (torch.abs(x) ** p)

    min_v = torch.as_tensor( 0.00001, device=x.device )
    return (torch.max(x,min_v) ** p) + (torch.max(-x,min_v) ** p) - min_v**p


class cvvdp_frame_buffers:
    def __init__(self) -> None:
        self.sw_buf = [None, None] # Sliding window buffer [test: Tensor, reference: Tensor] - stores frames for applying a temporal filter
        self.ra_buf = [[], []] # Read-ahead buffer [test: List, reference: List] - used for the symmetric padding


"""
ColorVideoVDP metric. Refer to pytorch_examples for examples on how to use this class. 

spatial_padding - how to pad areas outside the image when computing a multi-scale decomposition. 
    Pass: "zero" - zero padding, "symmetric" - mirror-like reflection, "valid" - ignore edges, None - use model's default (recommended)

temp_padding - how to pad frames before the first frame in the sequence when computing temporal filters. 
    Pass: "replicate" - repeat the first frame, "symmetric" - mirror-like reflection, None - use model's default (recommended)

gpu_mem - how much GPU memory (in GB) the metric is allowed to use. None - use all available memory.

block_frames - how many video frames are processed at once. None - select automatically (recommended).
    The value is limited so that no tensor exceeds 2 GiB (larger tensors cause errors on some GPUs).
"""
class cvvdp(vq_metric):
    def __init__(self, display_name="standard_4k", display_photometry=None, display_geometry=None, config_paths=[], 
                 heatmap=None, quiet=False, device=None, temp_padding=None, spatial_padding=None, use_checkpoints=False, 
                 dump_channels=None, gpu_mem = None, block_frames = None):
        self.quiet = quiet
        self.heatmap = heatmap
        self.heatmap_file = None
        self.heatmap_vw = None
        self.temp_padding = temp_padding
        self.spatial_padding = spatial_padding
        self.use_checkpoints = use_checkpoints # Used for end-to-end training, these are NOT model checkpoints
        self.gpu_mem = gpu_mem # how many GB of memory we are allowed to use
        self.block_frames = block_frames # how many frames to process at once (None - select automatically)
        self.proc_block_N = None # the max number of frames processed at once, reduced when the GPU runs out of memory
        self.training_mode = False

        assert heatmap in ["threshold", "supra-threshold", "raw", "none", None], "Unknown heatmap type"

        self.do_heatmap = (not self.heatmap is None) and (self.heatmap != "none")

        # Use GPU if available
        if device is None:
            if torch.cuda.is_available() and torch.cuda.device_count()>0:
                self.device = torch.device('cuda')
            elif torch.backends.mps.is_available():
                self.device = torch.device('mps')
            else:
                self.device = torch.device('cpu')
        else:
            self.device = torch.device(device) # also accepts strings, such as 'cuda'

        self.set_display_model(display_name, display_photometry=display_photometry, display_geometry=display_geometry, config_paths=config_paths)

        self.temp_resample = False  # When True, resample the temporal features to nominal_fps
        self.nominal_fps = 240

        self.load_config(config_paths)
        # if calibrated_ckpt is not None:
        #     self.update_from_checkpoint(calibrated_ckpt)

        self.dump_channels = dump_channels
        self.heatmap_pyr = None

    # Switch to training mode (e.g., to optimize memory allocation)
    def train(self, do_training=True):
        self.training_mode = do_training

    def load_config( self, config_paths ):

        #parameters_file = os.path.join(os.path.dirname(__file__), "fvvdp_data/fvvdp_parameters.json")
        self.parameters_file = utils.config_files.find( "cvvdp_parameters.json", config_paths )
        logging.debug( f"Loading ColorVideoVDP parameters from '{self.parameters_file}'" )
        parameters = utils.json2dict(self.parameters_file)

        #all common parameters between Matlab and Pytorch, loaded from the .json file
        self.mask_p = torch.as_tensor( parameters['mask_p'], device=self.device )
        self.mask_c = torch.as_tensor( parameters['mask_c'], device=self.device ) # content masking adjustment
        self.pu_dilate = parameters['pu_dilate']
        if self.pu_dilate>0:
            self.pu_blur = SeparableGaussianBlur(int(self.pu_dilate*4)+1, self.pu_dilate, device=self.device)
            self.pu_padsize = int(self.pu_dilate*2)

        self.beta = torch.as_tensor( parameters['beta'], device=self.device ) # The exponent of the spatial summation (p-norm)
        self.beta_t = torch.as_tensor( parameters['beta_t'], device=self.device ) # The exponent of the summation over time (p-norm)
        self.beta_tch = torch.as_tensor( parameters['beta_tch'], device=self.device ) # The exponent of the summation over temporal channels (p-norm)
        self.beta_sch = torch.as_tensor( parameters['beta_sch'], device=self.device ) # The exponent of the summation over spatial channels (p-norm)
        self.csf_sigma = torch.as_tensor( parameters['csf_sigma'], device=self.device )
        self.sensitivity_correction = torch.as_tensor( parameters['sensitivity_correction'], device=self.device ) # Correct CSF values in dB. Negative values make the metric less sensitive.
        self.masking_model = parameters['masking_model']
        if "texture" in self.masking_model:
            tex_blur_sigma = 8
            self.tex_blur = GaussianBlur(int(tex_blur_sigma*4)+1, tex_blur_sigma)
            self.tex_pad_size = int(tex_blur_sigma*2)

        self.csf = parameters['csf']
        self.local_adapt = parameters['local_adapt'] # Local adaptation: 'simple' or 'gpyr'
        self.contrast = parameters['contrast']  # One of: 'weber_g0_ref', 'weber_g1_ref', 'weber_g1', 'log'
        self.jod_a = torch.as_tensor( parameters['jod_a'], device=self.device )
        self.jod_exp = torch.as_tensor( parameters['jod_exp'], device=self.device )
        if self.spatial_padding is None:
            self.spatial_padding = parameters.get( 'spatial_padding', 'symmetric' )
        if self.temp_padding is None:
            self.temp_padding = parameters.get( 'temp_padding', 'symmetric' )

        if 'ce_g' in parameters:
            self.ce_g = torch.as_tensor( parameters['ce_g'], device=self.device )

        if 'k_c' in parameters:
            self.k_c = torch.as_tensor( parameters['k_c'], device=self.device )

        if 'temp_filter' in parameters:
            self.temp_filter = parameters['temp_filter']
        else:
            self.temp_filter = "default"

        if 'mask_q' in parameters:
            self.mask_q = torch.as_tensor( parameters['mask_q'], device=self.device )
        else:
            self.mask_q_sust = torch.as_tensor( parameters['mask_q_sust'], device=self.device )
            self.mask_q_trans = torch.as_tensor( parameters['mask_q_trans'], device=self.device )
        self.filter_len = torch.as_tensor( parameters['filter_len'], device=self.device )

        self.do_xchannel_masking = False if parameters['xchannel_masking'] == "off" else True
        self.xcm_weights = torch.as_tensor( parameters['xcm_weights'], device=self.device, dtype=torch.float32 )
        # Precompute the cross-channel masking weights (constant per model); consumed by mask_pool's einsum.

        self.image_int = torch.as_tensor( parameters['image_int'], device=self.device )

        if 'ch_chrom_w' in parameters:
            self.ch_chrom_w = torch.as_tensor( parameters['ch_chrom_w'], device=self.device ) # Chromatic channels (rg, vy) weight
            self.ch_trans_w = torch.as_tensor( parameters['ch_trans_w'], device=self.device ) # Transient channel weight
        else:
            # Deprecated - will be removed later
            self.ch_weights = torch.as_tensor( parameters['ch_weights'], device=self.device ) # Per-channel weight, Y-sust, rg, vy, Y-trans

        self.sigma_tf = torch.as_tensor( parameters['sigma_tf'], device=self.device ) # Temporal filter params, per-channel: Y-sust, rg, vy, Y-trans
        self.beta_tf = torch.as_tensor( parameters['beta_tf'], device=self.device ) # Temporal filter params, per-channel: Y-sust, rg, vy, Y-trans
        self.baseband_weight = torch.as_tensor( parameters['baseband_weight'], device=self.device )
        # if self.baseband_weight.numel()<4:
        #     self.baseband_weight = self.baseband_weight.repeat(4)
        self.dclamp_type = parameters['dclamp_type']  # clamping mode: soft or hard
        self.d_max = torch.as_tensor( parameters['d_max'], device=self.device ) # Clamping of difference values
        # Precompute elementwise powers
        self.mask_c_pow = 10.0**self.mask_c
        self.d_max_pow = 10.0**self.d_max
        self.version = parameters['version']

        self.lum_adapt_reference = parameters.get( 'lum_adapt_reference', True )
        self.omega = [0, 5]

        self.csf = castleCSF(csf_version=self.csf, device=self.device, config_paths=config_paths)

        # Mask to block selected channels, used in the ablation studies [Ysust, RB, YV, Ytrans]
        self.block_channels = torch.as_tensor( parameters['block_channels'], device=self.device, dtype=torch.bool ) if 'block_channels' in parameters else None

        self.old_band_peaks = parameters.get( 'old_band_peaks', False )
        self.lpyr_min_freq = parameters.get( 'lpyr_min_freq', 0.2 ) # The lowest frequency band of the pyramid (in cpd)

        # other parameters
        self.debug = False

    def update_from_checkpoint(self, ckpt):
        assert os.path.isfile(ckpt), f'Calibrated PyTorch checkpoint not found at: {ckpt}'
        # Read relevant parameters from state_dict
        prefix = 'params.'

        # weights_only=True: do not unpickle arbitrary objects (which could execute code)
        for key, value in torch.load(ckpt, map_location=self.device, weights_only=True)['state_dict'].items():
            if key.startswith(prefix):
                setattr(self, key[len(prefix):], value.to(self.device))


    def set_display_model(self, display_name="standard_4k", display_photometry=None, display_geometry=None, config_paths=[]):
        if display_photometry is None:
            self.display_photometry = vvdp_display_photometry.load(display_name, config_paths)
            self.display_name = display_name
        else:
            self.display_photometry = display_photometry
            if hasattr(display_photometry, 'short_name'):
                self.display_name = display_photometry.short_name
            else:
                self.display_name = "unspecified"

        if display_geometry is None:
            self.display_geometry = vvdp_display_geometry.load(display_name, config_paths)
        else:
            self.display_geometry = display_geometry

        self.pix_per_deg = self.display_geometry.get_ppd()
        #self.imgaussfilt = utils.ImGaussFilt(0.5 * self.pix_per_deg, self.device)
        self.lpyr = None

    '''
    Predict image/video quality using ColorVideoVDP.

    test_cont and reference_cont can be either numpy arrays or PyTorch tensors with images or video frames.
        Depending on the display model (display_photometry), the pixel values should be either display encoded, or absolute linear.
        The supported datatypes are float32, float16, uint16 and uint8.
    dim_order - a string with the order of dimensions of test_cont and reference_cont. The individual characters denote
        B - batch
        C - color channel
        F - frame
        H - height
        W - width
        Examples: "HW" - gray-scale image; "HWC" - color image; "FCHW" - color video
        The default order is "BCFHW". The processing can be a bit faster if data is provided in that order.
    frames_per_second - the frame rate of the video, 0 for images.
    heatmap_file - if set, the heatmap is written to this file (video or image) instead of being returned in stats['heatmap'].

    The temporal padding (how the frames before the first frame are generated) is set by the `temp_padding` argument of the constructor:
    "replicate" - repeat the first frame; "symmetric" - mirror the first frames; "valid" - no padding: the first frames (temporal
    filter length - 1) only initialise the filter and the quality is computed for the remaining frames (`stats['first_frame']`).
    '''
    def predict(self, test_cont, reference_cont, dim_order="BCFHW", frames_per_second=0, heatmap_file=None):

        test_vs = video_source_array( test_cont, reference_cont, frames_per_second, dim_order=dim_order, display_photometry=self.display_photometry )

        return self.predict_video_source(test_vs, heatmap_file=heatmap_file)

    '''
    Compute a loss function between test and reference images/videos. Used as an optimization term in which the loss is minimized.
    '''
    def loss(self, test_cont, reference_cont, dim_order="BCFHW", frames_per_second=0):

        test_vs = video_source_array( test_cont, reference_cont, frames_per_second, dim_order=dim_order, display_photometry=self.display_photometry )
        (Q_jod, stats) = self.predict_video_source(test_vs)
        return (10.-Q_jod)


    '''
    The same as `predict` but takes as input video_source_* object instead of Numpy/Pytorch arrays. Video source is recommended when processing long videos as it allows frame-by-frame loading.
    '''
    def predict_video_source(self, vid_source, heatmap_file=None ):
        # We assume the pytorch default NCDHW layout

        self.heatmap_file = heatmap_file

        vid_sz = vid_source.get_video_size() # H, W, F
        height, width, N_frames = vid_sz
        batch_sz = vid_source.get_batch_size()

        if batch_sz>1 and (self.heatmap is not None and self.heatmap!='none'):
            raise vq_exception( 'Heatmaps not supported when batches are used' )

        assert batch_sz==1 or self.device.type != 'mps', "Batch mode currently does not work correctly with MPS (most likely due to a PyTorch bug). Run on a CPU."

        # 'medium' is a bit slower than 'high' on 3090
        # torch.set_float32_matmul_precision('medium')

        if self.lpyr is None or self.lpyr.W!=width or self.lpyr.H!=height:
            if self.contrast.startswith("weber"):
                self.lpyr = weber_contrast_pyr(width, height, self.pix_per_deg, self.device, contrast=self.contrast, padding_type=self.spatial_padding, old_band_peaks=self.old_band_peaks, lpyr_min_freq=self.lpyr_min_freq)
            elif self.contrast.startswith("log"):
                self.lpyr = log_contrast_pyr(width, height, self.pix_per_deg, self.device, contrast=self.contrast, lpyr_min_freq=self.lpyr_min_freq)
            else:
                raise RuntimeError( f"Unknown contrast {self.contrast}" )

            if self.do_heatmap:
                self.heatmap_pyr = lpyr_dec_heatmap(width, height, self.pix_per_deg, self.device, padding_type=self.spatial_padding, old_band_peaks=self.old_band_peaks, lpyr_min_freq=self.lpyr_min_freq)

        #assert self.W == R_vid.shape[-1] and self.H == R_vid.shape[-2]
        #assert len(R_vid.shape)==5

        is_image = (N_frames==1)  # Can run faster on images

        if is_image:
            temp_ch = 1  # How many temporal channels
        else:
            temp_ch = 2
            self.F, omega_tmp = self.get_temporal_filters(vid_source.get_frames_per_second())
            self.filter_len = torch.numel(self.F[0])

        no_channels = 2+temp_ch

        # With temp_padding=='valid', the first v0 frames are used only to initialise the temporal filter
        # and the quality is computed for the remaining N_out frames
        v0 = self._get_valid_offset(vid_source, N_frames)
        N_out = N_frames - v0
        if v0>0:
            logging.debug( f"temp_padding='valid': the first {v0} frames initialise the temporal filter; the quality is computed for frames {v0}-{N_frames-1} ({N_out} frames)." )

        if self.do_heatmap and self.heatmap_file is None:
            dmap_channels = 1 if self.heatmap == "raw" else 3
            heatmap = torch.zeros([1,dmap_channels,N_out,height,width], dtype=torch.float16, device=torch.device('cpu')) # Store heatmap in the CPU memory
        else:
            heatmap = None

        Q_per_ch = None

        if self.device.type == 'cuda' and torch.cuda.is_available() and not is_image:
            # GPU utilization is better if we process many frames, but it requires more GPU memory
            pix_cnt = width*height*batch_sz
            block_N_frames = self.estimate_block_N(pix_cnt, N_out)
        else:
            block_N_frames = 1

        if self.debug:
            logging.debug( f"Processing a block of {block_N_frames} frames at a time.")

        # block_N_frames = min(block_N_frames,1)
        # print( f'Block of frames: {block_N_frames}')

        if self.contrast=="log":
            met_colorspace='logLMS_DKLd65'
        else:
            met_colorspace='DKLd65' # This metric uses DKL colorspace with d65 whitepoint

        if self.dump_channels:
            self.dump_channels.open(vid_source.get_frames_per_second())

        show_progress_bar = not is_image and not self.quiet

        fb = cvvdp_frame_buffers()
        # sw_buf = [None, None] # Sliding window buffer [test, reference] - stores frames for applying a temporal filter
        # ra_buf = [None, None] # Read-ahead buffer [test, reference]

        for ff in tqdm(range(0, N_out, block_N_frames), disable=not show_progress_bar):
            cur_block_N_frames = min(block_N_frames,N_out-ff) # How many frames in this block?

            R = self.read_block_of_frames(vid_source, no_channels, fb, block_N_frames, met_colorspace, ff, cur_block_N_frames)

            if self.dump_channels:
                self.dump_channels.dump_temp_ch(R)

            if self.use_checkpoints:
                # Used for training
                Q_per_ch_block, heatmap_block = checkpoint.checkpoint(self.process_block_of_frames, R, vid_sz, temp_ch, self.lpyr, is_image, use_reentrant=False)
            else:
                Q_per_ch_block, heatmap_block = self.process_block_of_frames_oom_safe(R, vid_sz, temp_ch, is_image)

            if Q_per_ch is None:
                Q_per_ch = torch.zeros((batch_sz,Q_per_ch_block.shape[1], N_out, Q_per_ch_block.shape[3]), device=self.device)

            ff_end = ff+Q_per_ch_block.shape[2]
            Q_per_ch[:,:,ff:ff_end,:] = Q_per_ch_block

            # print_large_tensors()

            if self.do_heatmap:
                if self.heatmap == "raw":
                    heatmap_vis = heatmap_block[0,...].detach()
                else:
                    ref_frame = R[:,0, :, :, :]
                    heatmap_vis = visualize_diff_map(heatmap_block, context_image=ref_frame, colormap_type=self.heatmap, use_cpu=self.device.type == 'mps').detach()

                if self.heatmap_file is None:
                    heatmap[:,:,ff:ff_end,...] = heatmap_vis.type(torch.float16).cpu()
                else:
                    if self.heatmap_vw is None:
                        if is_image:
                            self.heatmap_vw = ImageWriter( self.heatmap_file )
                        else:
                            self.heatmap_vw = VideoWriter( self.heatmap_file, hdr_mode=False, fps=vid_source.get_frames_per_second() )
    
                    for kk in range(heatmap_vis.shape[1]):
                        if heatmap_vis.shape[0]==1: # grayscale heatmap
                            self.heatmap_vw.write_frame_rgb((heatmap_vis[:,kk,:,:]/10).view((height,width,1)).tile((1,1,3)).cpu().numpy())
                        else:
                            self.heatmap_vw.write_frame_rgb(heatmap_vis[:,kk,:,:].permute((1,2,0)).cpu().numpy())


        N_frames = N_out # The number of frames for which the quality was computed
        if self.temp_resample: # This may not be needed anymore
            t_end = N_frames/vid_source.get_frames_per_second() # Video duration in s
            t_org = torch.linspace( 0., t_end, N_frames, device=self.device )
            N_frames_resampled = math.ceil(t_end * self.nominal_fps)
            t_resampled = torch.linspace( 0., N_frames_resampled/self.nominal_fps, N_frames_resampled, device=self.device )
            Q_per_ch = interp1dim2(t_org, Q_per_ch, t_resampled)
            N_frames = N_frames_resampled
            fps = self.nominal_fps
        else:
            fps = vid_source.get_frames_per_second()

        # print( Q_per_ch.mean(dim=(0,2)) )
        rho_band = self.lpyr.get_freqs()
        Q_jod = self.do_pooling_and_jods(Q_per_ch)

        stats = {}
        stats['Q_per_ch'] = Q_per_ch.detach().cpu().numpy() # the quality per channel and per frame
        stats['rho_band'] = rho_band # The spatial frequency per band in cpd
        stats['frames_per_second'] = fps
        stats['width'] = width
        stats['height'] = height
        stats['N_frames'] = N_frames
        stats['first_frame'] = v0 # The index of the first frame for which the quality was computed (>0 for temp_padding=='valid')
        stats['start_time'] = v0/vid_source.get_frames_per_second() if v0>0 else 0. # The time of that frame in seconds

        if self.dump_channels:
            self.dump_channels.close()

        if self.heatmap_vw is not None:
            self.heatmap_vw.close()
            self.heatmap_vw = None

        if heatmap is not None:
            stats['heatmap'] = heatmap

        if self.debug:
            logging.debug( f"Processing {block_N_frames} frames in a batch." )
            logging.debug( f"Filter length {self.filter_len} frames." )
            logging.debug( f"Resolution: {width}x{height} = {width*height/1e6} Mpixels" )
            # mem_allocated_peak = torch.cuda.max_memory_allocated(self.device)            
            # logging.debug( f"Memory allocated at start: {self.start_allocated/1e9} GB" )
            if hasattr( self, "sw_buf_allocated" ):
                logging.debug( f"Memory allocated for temp. filter buffers: {self.sw_buf_allocated/1e9} GB" )
            if self.device.type == 'cuda':
                logging.debug( f"Max memory allocated: {torch.cuda.max_memory_allocated(self.device)/1e9} GB" )
            # The model is:  total_mem = a + pix_cnt*(block_N_frames+filter_len-1)*b + pix_cnt*block_N_frames*c
            
        return (Q_jod.squeeze(), stats)

    # The number of the first frames that are used only to initialise the temporal filter (temp_padding=='valid').
    # The quality is computed starting from that frame. 0 for other padding types, images and pre-filtered video sources.
    def _get_valid_offset( self, vid_source, N_frames ):
        if self.temp_padding != "valid" or N_frames==1 or getattr(vid_source, 'is_temporally_filtered', False):
            return 0
        fl = int(self.filter_len)
        if N_frames < fl:
            raise vq_exception( f"The video has {N_frames} frames, but temp_padding='valid' requires at least {fl} frames (the length of the temporal filter at {vid_source.get_frames_per_second()} fps). Use 'replicate' or 'symmetric' temporal padding instead." )
        return fl-1

    # Get a positive index of a frame for symmetric padding
    # If a video is too short to match the filter length, it will replicate frames back and forth in a ping-pong manner
    def _get_symmetric_frame_index( self, frame_ind, frame_count ):
        is_even = (math.floor((abs(frame_ind)-1)/(frame_count-1)) % 2)==0
        if is_even:
            return ((abs(frame_ind)-1) % (frame_count-1))+1
        else:
            return (frame_ind % (frame_count-1))

    # Reads a block of frames and applies temporal filter, as needed
    def read_block_of_frames(self, vid_source, no_channels, fb, block_N_frames, met_colorspace, ff, cur_block_N_frames):

        vid_sz = vid_source.get_video_size() # H, W, F
        height, width, N_frames = vid_sz
        batch_sz = vid_source.get_batch_size()
        fl = self.filter_len

        is_image = (N_frames==1)  # Can run faster on images
        v0 = self._get_valid_offset(vid_source, N_frames) # Index of the source frame for the output frame 0 (>0 for temp_padding=='valid')

        if is_image:
            R = torch.empty((batch_sz, 6, 1, height, width), device=self.device)
            R[:,0::2, :, :, :] = vid_source.get_test_frame(0, device=self.device, colorspace=met_colorspace)
            R[:,1::2, :, :, :] = vid_source.get_reference_frame(0, device=self.device, colorspace=met_colorspace)

        else: # This is video
            #if self.debug: print("Frame %d:\n----" % ff)
            # Check if video source provides pre-filtered temporal channels (e.g., SPEM extension)
            is_pre_filtered = getattr(vid_source, 'is_temporally_filtered', False)

            if is_pre_filtered:
                # Bypass path: frames are already temporally filtered
                # Output R structure: [T-AchS, R-AchS, T-RG, R-RG, T-YV, R-YV, T-AchT, R-AchT]
                R = torch.zeros((batch_sz, 8, cur_block_N_frames, height, width), device=self.device)

                for fi in range(cur_block_N_frames):
                    # Fetch reference first so optical flow is computed and cached
                    # before test frame needs it (SPEM computes flow from reference only)
                    R_filt = vid_source.get_reference_frame(ff+fi, device=self.device, colorspace='DKLd65_trans')
                    T_filt = vid_source.get_test_frame(ff+fi, device=self.device, colorspace='DKLd65_trans')

                    # Map to interleaved 8-channel structure
                    # Channels 0-2: DKL sustained (Ach, RG, YV)
                    # Channel 3: DKL Ach-Transient
                    for ch in range(4):
                        R[:, ch*2, fi, :, :] = T_filt[:, ch, 0, :, :]
                        R[:, ch*2+1, fi, :, :] = R_filt[:, ch, 0, :, :]

            else:
                # Standard path: perform temporal filtering
                if ff == 0: # First frame
                    buf_len = fl+block_N_frames-1
                    fb.sw_buf[0] = torch.zeros((batch_sz,3,buf_len,height,width), device=self.device, dtype=torch.float32)  # In some cases, it should be possible to use float16
                    fb.sw_buf[1] = torch.zeros((batch_sz,3,buf_len,height,width), device=self.device, dtype=torch.float32)

                    if self.debug and self.device.type == 'cuda' and not hasattr( self, 'sw_buf_allocated' ):
                        # Memory allocated after creating buffers for temporal filters
                        self.sw_buf_allocated = torch.cuda.max_memory_allocated(self.device)

                    if self.temp_padding == "valid":
                        # No padding: the first fl-1 frames of the video initialise the filter
                        for fi in range(fl-1):
                            fb.sw_buf[0][:,:,fi:fi+1,:,:] = vid_source.get_test_frame(fi, device=self.device, colorspace=met_colorspace)
                            fb.sw_buf[1][:,:,fi:fi+1,:,:] = vid_source.get_reference_frame(fi, device=self.device, colorspace=met_colorspace)

                    for fi in range(cur_block_N_frames):
                        ind = fl+fi-1
                        fb.sw_buf[0][:,:,ind:ind+1,:,:] = vid_source.get_test_frame(v0+ff+fi, device=self.device, colorspace=met_colorspace)
                        fb.sw_buf[1][:,:,ind:ind+1,:,:] = vid_source.get_reference_frame(v0+ff+fi, device=self.device, colorspace=met_colorspace)

                    if self.temp_padding == "valid":
                        pass # Already initialised above

                    elif self.temp_padding == "replicate":
                        ind = fl-1
                        fb.sw_buf[0][:,:,0:fl-1,:,:] = fb.sw_buf[0][:,:,ind:ind+1,:,:] # Replicate the first frame
                        fb.sw_buf[1][:,:,0:fl-1,:,:] = fb.sw_buf[1][:,:,ind:ind+1,:,:] # Replicate the first frame

                    elif self.temp_padding == "symmetric":

                        # If the cur_block_N_frames smaller than the filter length, we need to read those frames ahead
                        frames_in_video = N_frames-ff-cur_block_N_frames # How many frames are left unread in the video
                        for fi in range(min(max(fl-cur_block_N_frames,0),frames_in_video)):
                            ind = ff+cur_block_N_frames+fi
                            fb.ra_buf[0].append(vid_source.get_test_frame(ind, device=self.device, colorspace=met_colorspace))
                            fb.ra_buf[1].append(vid_source.get_reference_frame(ind, device=self.device, colorspace=met_colorspace))

                        for fi in range(-fl+1,0):
                            pos_ind = self._get_symmetric_frame_index(fi, N_frames)
                            buf_ind = fi+fl-1
                            if pos_ind < cur_block_N_frames: # whether the frame is in current buffer
                                sw_ind = pos_ind + fl-1
                                fb.sw_buf[0][:,:,buf_ind:buf_ind+1,:,:] = fb.sw_buf[0][:,:,sw_ind:sw_ind+1,:,:]
                                fb.sw_buf[1][:,:,buf_ind:buf_ind+1,:,:] = fb.sw_buf[1][:,:,sw_ind:sw_ind+1,:,:]
                            else: # use the read-ahead buffer
                                ra_ind = pos_ind - cur_block_N_frames
                                fb.sw_buf[0][:,:,buf_ind:buf_ind+1,:,:] = fb.ra_buf[0][ra_ind]
                                fb.sw_buf[1][:,:,buf_ind:buf_ind+1,:,:] = fb.ra_buf[1][ra_ind]

                    else:
                        raise RuntimeError( f'Unknown padding method "{self.temp_padding}"' )
                else:
                    # scroll the sliding window buffers
                    # Tensor splicing leads to strange errors with videos; switching to torch.roll()
                    # sw_buf[0][:,:,0:-cur_block_N_frames,:,:] = sw_buf[0][:,:,cur_block_N_frames:,:,:]
                    # sw_buf[1][:,:,0:-cur_block_N_frames,:,:] = sw_buf[1][:,:,cur_block_N_frames:,:,:]
                    fb.sw_buf[0] = torch.roll(fb.sw_buf[0], shifts=-block_N_frames, dims=2)
                    fb.sw_buf[1] = torch.roll(fb.sw_buf[1], shifts=-block_N_frames, dims=2)

                    for fi in range(cur_block_N_frames):
                        ind=fl+fi-1
                        if fb.ra_buf[0]: # if read-ahead buffer is not empty
                            fb.sw_buf[0][:,:,ind:ind+1,:,:] = fb.ra_buf[0].pop(0)
                            fb.sw_buf[1][:,:,ind:ind+1,:,:] = fb.ra_buf[1].pop(0)
                        else:
                            fb.sw_buf[0][:,:,ind:ind+1,:,:] = vid_source.get_test_frame(v0+ff+fi, device=self.device, colorspace=met_colorspace)
                            fb.sw_buf[1][:,:,ind:ind+1,:,:] = vid_source.get_reference_frame(v0+ff+fi, device=self.device, colorspace=met_colorspace)

                # Channel order: test-sustained-Y, ref-sustained-Y, test-rg, ref-rg, test-yv, ref-yv, test-transient-Y, ref-transient-Y
                # Images do not have the two last channels
                R = torch.zeros((batch_sz, 8, cur_block_N_frames, height, width), device=self.device)

                for cc in range(no_channels): # Iterate over chromatic and temporal channels
                    # 1D filter over time (over frames)
                    corr_filter = self.F[cc].flip(0).view([1,1,self.F[cc].shape[0],1,1])
                    sw_ch = 0 if cc==3 else cc # color channel in the sliding window
                    for fi in range(cur_block_N_frames):
                        R[:,(cc*2+0):(cc*2+1), fi:(fi+1), :, :] = (fb.sw_buf[0][:, sw_ch:(sw_ch+1), fi:(fl+fi), :, :] * corr_filter).sum(dim=-3,keepdim=True) # Test
                        R[:,(cc*2+1):(cc*2+2), fi:(fi+1), :, :] = (fb.sw_buf[1][:, sw_ch:(sw_ch+1), fi:(fl+fi), :, :] * corr_filter).sum(dim=-3,keepdim=True) # Reference
        return R

    # Select how many frames are processed in a single block. pix_cnt is width*height*batch_size.
    # The block is the smallest that fully utilizes the GPU (TARGET_BLOCK_PIXELS), limited by the available memory,
    # and it never results in tensors larger than MAX_TENSOR_BYTES (which would produce errors or incorrect results).
    def select_block_N(self, vid_source, pix_cnt, N_frames, is_image):
        if is_image:
            return 1

        N_index = max(1, MAX_TENSOR_BYTES // (8*4*pix_cnt)) # R has 8 channels of 4-byte floats

        if self.block_frames is not None:
            block_N_frames = int(self.block_frames)
            if block_N_frames > N_index:
                logging.warning( f"Block of {block_N_frames} frames is too large for this resolution, using {N_index} frames instead." )
                block_N_frames = N_index
        elif self.device.type == 'cuda' and torch.cuda.is_available():
            # GPU utilization is better if we process many frames, but it requires more GPU memory
            N_perf = max(1, round(TARGET_BLOCK_PIXELS/pix_cnt))
            N_mem = self.estimate_block_N(pix_cnt, self.filter_len)
            block_N_frames = min(N_perf, N_index, N_mem)
            if self.debug:
                logging.debug( f"Block of frames limited by: performance={N_perf}, tensor size={N_index}, memory={N_mem}" )
        else:
            block_N_frames = 1

        block_N_frames = max(1, min(block_N_frames, N_frames))

        # Decode the next block of frames while the current one is processed on the GPU
        if hasattr(vid_source, 'set_prefetch_frames'):
            vid_source.set_prefetch_frames(block_N_frames+1)

        return block_N_frames

    # Process a block of frames. If the GPU runs out of memory, split the block into smaller
    # sub-blocks and try again. This is possible because all the operations in process_block_of_frames
    # are done for each frame independently (temporal filtering is done in read_block_of_frames).
    def process_block_of_frames_oom_safe(self, R, vid_sz, temp_ch, is_image):
        N = R.shape[-3]
        while True:
            sub_N = N if self.proc_block_N is None else min(N, self.proc_block_N)
            try:
                if sub_N == N:
                    return self.process_block_of_frames(R, vid_sz, temp_ch, self.lpyr, is_image)

                Q_blocks, H_blocks = [], []
                for f0 in range(0, N, sub_N):
                    Q_b, H_b = self.process_block_of_frames(R[:,:,f0:(f0+sub_N),...].contiguous(), vid_sz, temp_ch, self.lpyr, is_image)
                    Q_blocks.append(Q_b)
                    H_blocks.append(H_b)
                heatmap_block = None if H_blocks[0] is None else torch.cat(H_blocks, dim=2)
                return torch.cat(Q_blocks, dim=2), heatmap_block

            except torch.cuda.OutOfMemoryError:
                if sub_N <= 1:
                    raise
                if self.proc_block_N is None:
                    logging.warning( f"Out of GPU memory when processing {sub_N} frames at once. Retrying with smaller blocks. Consider passing a smaller `--block-frames` or `--gpu-mem`." )
                self.proc_block_N = sub_N//2
                torch.cuda.empty_cache()

    # Determine how many frames we can fit in the GPU memory
    def estimate_block_N(self, pix_cnt, filter_len):
        # Determine how much memory we have
        mem_avail = None
        if has_nvml:
            # This is more accurate estimate
            try:
                nvmlInit()
                dev_index = self.device.index if self.device.index is not None else torch.cuda.current_device()
                h = nvmlDeviceGetHandleByIndex(dev_index)
                info = nvmlDeviceGetMemoryInfo(h)
                mem_avail = info.free - 1e9  # We reserving some space, not to use all the memory
            except Exception as e:
                # NVML can fail while CUDA still works (e.g., a driver/library version mismatch after a driver update)
                logging.warning( f"NVML failed ({e}); using CUDA to query free GPU memory" )
        if mem_avail is None and hasattr(torch.cuda, "mem_get_info"):
            free, _ = torch.cuda.mem_get_info(self.device)
            mem_avail = free - 1e9
        if mem_avail is None:
            # Torch does not allow us to querry the free memory on the GPU so this is an inaccurate estimate - likely to fail if other applications are using a GPU
            total = torch.cuda.get_device_properties(self.device).total_memory
            allocated = torch.cuda.memory_allocated(self.device)
            mem_avail = total-allocated - 2e9  # Total available minus 2G (used by other apps)

        if not self.gpu_mem is None:
            mem_avail = min(int(self.gpu_mem*1e9), mem_avail)

        # Estimate how much we need for processing
        # The model is:  total_mem = a + pix_cnt*(block_N_frames+filter_len-1)*b + pix_cnt*block_N_frames*c
        a = 1.6e9
        b = 24 # 2 sliding-window buffers (test and reference) x 3 channel x 4-byte float
        if os.name == 'nt': # For some reason, more memory is consumed on Windows
            c = 450 if not self.training_mode else 800 # A different value for training
        else:
            c = 400 if not self.training_mode else 800 # A different value for training

        # Leave a safety margin, as the model is only approximate
        mem_avail = 0.8*mem_avail

        block_N_frames = int(math.floor((mem_avail-a-pix_cnt*(filter_len-1)*b)/(pix_cnt*b+pix_cnt*c))) # how many frames can we fit into memory
        # The size of the tensors is limited in select_block_N()

        if self.debug:
            logging.debug( f"Available memory (PyTorch): {mem_avail_pytorch/1e9} GB")            
            total_mem_est = a + pix_cnt*(block_N_frames+filter_len-1)*b + pix_cnt*block_N_frames*c
            logging.debug( f"Estimated memory use: {total_mem_est/1e9} GB")

        return block_N_frames


    def get_ch_weights(self, no_channels):
        if hasattr(self, 'ch_chrom_w'):
            per_ch_w_all = torch.stack( [torch.as_tensor(1., device=self.ch_chrom_w.device), self.ch_chrom_w, self.ch_chrom_w, self.ch_trans_w] )
        else:
            # Deprecated - will be removed later
            per_ch_w_all = self.ch_weights

        # Weights for the channels: sustained, RG, YV, [transient]
        per_ch_w = per_ch_w_all[0:no_channels].view(1,-1,1,1)
        return per_ch_w


    # Perform pooling with per-band weights and map to JODs
    def do_pooling_and_jods(self, Q_per_ch):
        # Q_per_ch[batch,channel,frame,sp_band]

        no_channels = Q_per_ch.shape[1]
        no_frames = Q_per_ch.shape[2]
        no_bands = Q_per_ch.shape[3]

        per_ch_w = self.get_ch_weights( no_channels )

        # Weights for the spatial bands
        per_sband_w = torch.ones( (1,no_channels,1,no_bands), dtype=torch.float32, device=self.device)
        per_sband_w[:,:,0,-1] = self.baseband_weight[0:no_channels]

        #from pycvvdp.interp import interp1
        #per_sband_w = torch.exp(interp1( self.quality_band_freq_log, self.quality_band_w_log, torch.log(torch.as_tensor(rho_band, device=self.device)) ))[:,None,None]

        Q_sc = self.lp_norm(Q_per_ch*per_ch_w*per_sband_w, self.beta_sch, dim=3, normalize=False)  # Sum across spatial bands

        is_image = (no_frames==1)
        t_int = self.image_int if is_image else 1.0 # Integration correction for images

        if not self.block_channels is None:
            Q_tc = self.lp_norm(Q_sc[self.block_channels[0:no_channels],...], self.beta_tch, dim=1, normalize=False)  # Sum across temporal and chromatic channels
        else:
            Q_tc = self.lp_norm(Q_sc,     self.beta_tch, dim=1, normalize=False)  # Sum across temporal and chromatic channels

        if is_image:
            Q = Q_tc * t_int
        else:
            Q = self.lp_norm(Q_tc,     self.beta_t,   dim=2, normalize=True)   # Sum across frames

        Q = Q.squeeze()

        Q_JOD = self.met2jod(Q)
        return Q_JOD

    # Convert contrast differences to JODs
    def met2jod(self, Q):

        # We could use
        # Q_JOD = 10. - self.jod_a * Q**self.jod_exp
        # but it does not differentiate well near Q=0

        Q_t = 0.1
        jod_a_p = self.jod_a * (Q_t**(self.jod_exp-1.))

        Q_JOD = torch.empty_like(Q)
        Q_JOD[Q<=Q_t] = 10. - jod_a_p * Q[Q<=Q_t]
        Q_JOD[Q>Q_t] = 10. - self.jod_a * (Q[Q>Q_t]**self.jod_exp)
        return Q_JOD

    def compute_CSF( self, bb, logL_bkg, rho_band, batch_sz, all_ch, block_N_frames ):
        rho = rho_band[bb] # Spatial frequency in cpd
        ch_height, ch_width = logL_bkg.shape[-2], logL_bkg.shape[-1]
        S_ref = torch.empty((batch_sz,all_ch,block_N_frames,ch_height,ch_width), device=self.device)
        if self.lum_adapt_reference: # For backward compatibility
            S_test = S_ref
        else:
            S_test = torch.empty((batch_sz,all_ch,block_N_frames,ch_height,ch_width), device=self.device)
        for cc in range(all_ch):
            tch = 0 if cc<3 else 1  # Sustained or transient
            cch = cc if cc<3 else 0 # Y, rg, yv
            if self.lum_adapt_reference:
                # The sensitivity is computed assuming the adaptation to the luminance of the sustained channel of the reference image only
                S_ref[:,cc:(cc+1),:,:,:] = self.csf.sensitivity(rho, self.omega[tch], logL_bkg[...,1:2,:,:,:], cch, self.csf_sigma) * 10.0**(self.sensitivity_correction/20.0)
            else:
                # The sensitivity is computed assuming the adaptation to the luminance of the sustained channel of either the test or reference image
                S_both = self.csf.sensitivity(rho, self.omega[tch], logL_bkg[...,0:2,:,:,:], cch, self.csf_sigma) * 10.0**(self.sensitivity_correction/20.0)
                S_test[:,cc:(cc+1),:,:,:] = S_both[:,0:1,:,:,:]
                S_ref[:,cc:(cc+1),:,:,:] = S_both[:,1:2,:,:,:]
        return (S_test, S_ref)

    # @torch.compile
    def process_block_of_frames(self, R, vid_sz, temp_ch, lpyr, is_image):
        # R[batch,channels,frames,width,height]
        # Channel order: test-sustained-Y, ref-sustained-Y, test-rg, ref-rg, test-yv, ref-yv, test-transient-Y, ref-transient-Y
        # Images do not have the two last channels
        #height, width, N_frames = vid_sz
        all_ch = 2+temp_ch
        batch_sz = R.shape[0]

        #torch.autograd.set_detect_anomaly(True)

        # if self.contrast=="log":
        #     R = lms2006_to_dkld65( torch.log10(R.clip(min=1e-5)) )

        # Perform Laplacian pyramid decomposition
        B_bands, L_bkg_pyr = lpyr.decompose(R)

        if self.debug: assert len(B_bands) == lpyr.get_band_count()

        if self.dump_channels:
            self.dump_channels.dump_lpyr(lpyr, B_bands)


        # if self.do_heatmap:
        #     Dmap_pyr_bands, Dmap_pyr_gbands = self.heatmap_pyr.decompose( torch.zeros([1,1,height,width], dtype=torch.float, device=self.device))

        # L_bkg_bb = [None for i in range(lpyr.get_band_count()-1)]

        rho_band = lpyr.get_freqs()
        rho_band[lpyr.get_band_count()-1] = 0.1 # Baseband

        Q_per_ch_block = None
        block_N_frames = R.shape[-3]

        for bb in range(lpyr.get_band_count()):  # For each spatial frequency band

            is_baseband = (bb==(lpyr.get_band_count()-1))

            B_bb = lpyr.get_band(B_bands, bb)
            T_f = B_bb[:,0::2,...] # Test
            R_f = B_bb[:,1::2,...] # Reference

            logL_bkg = lpyr.get_gband(L_bkg_pyr, bb)

            # Compute CSF
            (S_test, S_ref) = self.compute_CSF( bb, logL_bkg, rho_band, batch_sz, all_ch, block_N_frames )

            if is_baseband:
                D = torch.abs(T_f*S_test-R_f*S_ref)
            else:
                # dimensions: [channel,frame,height,width]
                D = self.apply_masking_model(T_f, R_f, S_test, S_ref)

            if Q_per_ch_block is None:
                Q_per_ch_block = torch.empty((batch_sz,all_ch, block_N_frames, lpyr.get_band_count()), device=self.device)

            #assert (not D.isnan().any()) and (not D.isinf().any()) and (D>=0).all(), "Must not be nan and must be positive"

            Q_per_ch_block[:,:,:,bb] = self.lp_norm(D, self.beta, dim=(-2,-1), normalize=True, keepdim=False) # Pool across all pixels (spatial pooling)

            if self.do_heatmap:

                # We need to reduce the differences across the channels using the right weights
                # Weights for the channels: sustained, RG, YV, [transient]
                t_int = self.image_int if is_image else 1.0
                per_ch_w = self.get_ch_weights( all_ch ).view(-1,1,1,1) * t_int
                if is_baseband:
                    per_ch_w *= self.baseband_weight[0:all_ch].view(-1,1,1,1)

                D_chr = self.lp_norm(D*per_ch_w, self.beta_tch, dim=-4, normalize=False)  # Sum across temporal and chromatic channels
                self.heatmap_pyr.set_lband(bb, D_chr)

            if self.dump_channels:
                width = R.shape[-1]
                height = R.shape[-2]
                t_int = self.image_int if is_image else 1.0
                per_ch_w = self.get_ch_weights( all_ch ).view(-1,1,1,1) * t_int
                self.dump_channels.set_diff_band(width, height, lpyr.ppd, bb, D*per_ch_w, padding_type=self.spatial_padding, old_band_peaks=self.old_band_peaks, lpyr_min_freq=self.lpyr_min_freq)

        if self.do_heatmap:
            heatmap_block = 1.-(self.met2jod( self.heatmap_pyr.reconstruct() )/10.)
        else:
            heatmap_block = None

        if self.dump_channels:
            self.dump_channels.dump_diff()

        return Q_per_ch_block, heatmap_block

    def mask_pool(self, C):
        # Cross-channel masking
        num_ch = C.shape[-4]
        if self.do_xchannel_masking:
            self.xcm_pow = 2**self.xcm_weights
            W = torch.reshape(self.xcm_pow, (4, 4))[:num_ch, :num_ch]
            M = utils.mix_channels(W.T, C) # The same as torch.einsum('bkfhw,kc->bcfhw', C, W), but avoids BLAS errors for very large tensors
        else:
            cm_weights = torch.reshape( (2**self.xcm_weights), (1,4,1,1,1) )[:,:num_ch,...]
            M = C * cm_weights
        return M

    def ce_overconstancy(self, C, S):
        num_ch = C.shape[0]
        zero_tens = torch.as_tensor(0., device=C.device)
        C_t = torch.minimum( 1/S, torch.as_tensor(1.99, device=C.device) )
        p_t = 0.7
        gain = torch.reshape( torch.as_tensor( [10., 14., 2.1, 10.], device=C.device), (4, 1, 1, 1) )[:num_ch,...]
        C_p = torch.maximum( pow_neg((C - C_t)/(2.0-C_t), p_t)*gain + 1.0, zero_tens )
        return C_p


    def transd_overconstancy(self, C, S):
        num_ch = C.shape[0]
        zero_tens = torch.as_tensor(0., device=C.device)
        C_t = torch.minimum( 1/S, torch.as_tensor(1.99, device=C.device) )
        p_t = 0.7
        gain = torch.reshape( torch.as_tensor( [10., 14., 2.1, 10.], device=C.device), (4, 1, 1, 1) )[:num_ch,...]
        C_p = torch.maximum( pow_neg((C - C_t)/(2.0-C_t), p_t)*gain + 1.0, zero_tens )

        M = self.mask_pool(torch.abs(C_p))

        p = self.mask_p
        q = self.mask_q[0:num_ch].view(num_ch,1,1,1)

        #assert torch.all(M>=0), "M must be positive"
        #assert torch.all(C_p>=0), "C_p must be positive"

        D = 2 * pow_neg(C_p, p) / (1 + M**q)

        #assert not D.isnan().any(), "Must not be nan"

        return D

    def cm_transd(self, C_p):
        num_ch = C_p.shape[0]

        p = self.mask_p
        q = self.mask_q[0:num_ch].view(num_ch,1,1,1)

        M = self.phase_uncertainty(self.mask_pool(safe_pow(torch.abs(C_p),q)))

        D_max = self.d_max_pow

        return D_max * pow_neg( C_p, p ) / (0.2 + M)

    # a differentiable sign function
    def diff_sign(self, x):
        if x.requires_grad:
            return torch.tanh(10000.0 * x)
        else:
            return torch.sign(x)

    def apply_masking_model(self, T, R, S_test, S_ref):
        # T - test contrast tensor T[batch,channel,frame,width,height]
        # R - reference contrast tensor
        # S - sensitivity

        if self.masking_model in [ "mult-none", "add-transducer", "mult-transducer", "add-mutual", "mult-mutual", "mult-mutual-old", "add-similarity", "mult-similarity", "mult-transducer-texture", "add-transducer-texture" ]:
            num_ch = T.shape[-4]
            if self.masking_model.startswith( "add" ):
                zero_tens = torch.as_tensor(0., device=T.device)
                ch_gain = self.ce_g * torch.reshape( torch.as_tensor( [1, 1.7, 0.237, 1.], device=T.device), (1, 4, 1, 1, 1) )[:,:num_ch,...] 
                C_t = 1/S_test
                C_r = 1/S_ref
                T_p = self.diff_sign(T) * torch.maximum( (torch.abs(T)-C_t)*ch_gain + 1, zero_tens )
                R_p = self.diff_sign(R) * torch.maximum( (torch.abs(R)-C_r)*ch_gain + 1, zero_tens )
            else:
                if self.masking_model.endswith( "mutual-old" ):
                    T_p = T * S_test
                    R_p = R * S_ref
                else:
                    ch_gain = torch.reshape( torch.as_tensor( [1, 1.45, 1, 1.], device=T.device), (1, 4, 1, 1, 1) )[:,:num_ch,...] 
                    T_p = T * S_test * ch_gain
                    R_p = R * S_ref * ch_gain

            if self.masking_model.endswith( "none" ):
                D = self.clamp_diffs(torch.abs(T_p-R_p))
            elif self.masking_model.endswith( "transducer" ):
                D = torch.abs(self.cm_transd(T_p)-self.cm_transd(R_p))
            elif self.masking_model.endswith( "mutual" ):

                M_mm = self.phase_uncertainty(torch.min( torch.abs(T_p), torch.abs(R_p) ))
                p = self.mask_p
                q = self.mask_q[0:num_ch].view(num_ch,1,1,1)

                M = self.mask_pool(safe_pow(M_mm,q))

                #D_band = safe_pow(torch.abs(T_p - R_p),p)
                # k_c = self.k_c
                # D_clamped = k_c*D_band / (k_c + D_band)
                #D = D_clamped / (1 + M)
                D_u = safe_pow(torch.abs(T_p - R_p),p) / (1 + M)
                D = self.clamp_diffs( D_u )

            elif self.masking_model.endswith( "mutual-old" ):

                M_mm = self.phase_uncertainty(torch.min( torch.abs(T_p), torch.abs(R_p) ))
                p = self.mask_p
                q = self.mask_q[0:num_ch].view(1,num_ch,1,1,1)

                M = self.mask_pool(torch.abs(M_mm))

                D_band = safe_pow(torch.abs(T_p - R_p),p)
                D_m = D_band / (1 + safe_pow(M,q))

                #D = self.clamp_diffs( D_m )
                k_c = self.k_c
                D = k_c*D_m / (k_c + D_m)

            elif self.masking_model.endswith( "transducer-texture" ):

                if T_p.shape[-2] <= self.tex_pad_size or T_p.shape[-1] <= self.tex_pad_size:
                    D = torch.abs(self.cm_transd(T_p)-self.cm_transd(R_p))
                else:
                    T_t = self.cm_transd(T_p)
                    R_t = self.cm_transd(R_p)

                    mu_T = self.tex_blur.forward(T_t)
                    mu_R = self.tex_blur.forward(R_t)

                    mu_T_sq = mu_T * mu_T
                    mu_R_sq = mu_R * mu_R
                    #mu_TR = mu_T * mu_R

                    sigma_T_sq = (self.tex_blur.forward(T_t * T_t) - mu_T_sq).clamp(min=0.)
                    sigma_R_sq = (self.tex_blur.forward(R_t * R_t) - mu_R_sq).clamp(min=0.)
                    #sigma_TR = compensation * (gaussian_filter(X * Y, win) - mu1_mu2)

                    #cs_map = (2 * sigma12 + C2) / (sigma1_sq + sigma2_sq + C2)  # set alpha=beta=gamma=1
                    #ssim_map = ((2 * mu1_mu2 + C1) / (mu1_sq + mu2_sq + C1)) * cs_map

                    D = torch.abs(mu_T-mu_R) + torch.abs(sigma_T_sq.sqrt()-sigma_R_sq.sqrt())

            else: # similarity
                T_p_m = self.phase_uncertainty(self.mask_pool(torch.abs(T_p)))
                R_p_m = self.phase_uncertainty(self.mask_pool(torch.abs(R_p)))
    
                D_max = self.d_max_pow
                epsilon = D_max-1

                D = D_max - D_max*(2*torch.abs(T_p)*torch.abs(R_p)+epsilon)/(T_p_m*T_p_m + R_p_m*R_p_m + epsilon)

            # if not str(self.device) == "mps": # The reduction below does not work on MPS
            assert not (D.view(-1).isnan().any() or D.view(-1).isinf().any()), "Must not be NaN nor Inf"
        else:
            raise RuntimeError( f"Unknown masking model {self.masking_model}" )

        return D

    def clamp_diffs(self,D):
        if self.dclamp_type == "hard":
            Dc = torch.clamp(D, max=self.d_max_pow)
        elif self.dclamp_type == "soft":
            max_v = self.d_max_pow
            Dc = max_v * D / (max_v + D)
        elif self.dclamp_type == "none":
            Dc = D
        elif self.dclamp_type == "per_channel":
            num_ch = D.shape[0]
            max_v = self.d_max_pow[:num_ch,...].view(-1,1,1,1)
            Dc = max_v * D / (max_v + D)
        else:
            raise RuntimeError( f"Unknown difference clamping type {self.dclamp_type}" )

        return Dc


    def phase_uncertainty(self, M):
        # Blur only when the image is larger then the required pad size
        if self.pu_dilate != 0 and M.shape[-2]>self.pu_padsize and M.shape[-1]>self.pu_padsize:
            #M_pu = utils.imgaussfilt( M, self.pu_dilate ) * torch.pow(10.0, self.mask_c)
            H, W = M.shape[-2], M.shape[-1] # We need to reshape because the Gaussian does not work with 5D tensors
            M_pu = self.pu_blur.forward(M.view(-1,1,H,W)).view( M.shape[0:-2] + (H,W) ) * self.mask_c_pow
        else:
            M_pu = M * self.mask_c_pow
        return M_pu

    def phase_uncertainty_no_c(self, M):
        # Blur only when the image is larger then the required pad size
        if self.pu_dilate != 0 and M.shape[-2]>self.pu_padsize and M.shape[-1]>self.pu_padsize:
            #M_pu = utils.imgaussfilt( M, self.pu_dilate ) * torch.pow(10.0, self.mask_c)
            M_pu = self.pu_blur.forward(M)
        else:
            M_pu = M
        return M_pu

    def mask_func_perc_norm(self, G, G_mask ):
        # Masking on perceptually normalized quantities (as in Daly's VDP)
        p = self.mask_p
        if self.masking_model == "none":
            R = torch.pow(G,p)
        else:
            no_channels = G_mask.shape[0]
            if hasattr( self, 'mask_q' ):
                q = self.mask_q[0:no_channels].view(no_channels,1,1,1)
            else:
                q_sust = self.mask_q_sust.clamp(1.0, 7.0)
                q_trans = self.mask_q_trans.clamp(1.0, 7.0)
                if no_channels==3: # image
                    q = torch.stack( [q_sust, q_sust, q_sust], dim=0 ).view(3,1,1,1)
                else: # video
                    q = torch.stack( [q_sust, q_sust, q_sust, q_trans], dim=0 ).view(4,1,1,1)

            if self.masking_model == "smooth_clamp_cont":
                R = torch.div( self.smooth_clamp_cont(G, p), 1. + safe_pow(G_mask, q) )
            else:
                R = torch.div(safe_pow(G,p), 1. + safe_pow(G_mask, q))
        return R

    def smooth_clamp_cont( self, C, p ):
        max_v = self.d_max_pow
        C_clamped = torch.div( (max_v*(C**p)+1), (max_v + C**p) )
        return C_clamped


    def compute_local_contrast(self, T_f, R_f, lpyr, L_bkg_pyr, bb):
        if self.local_adapt=="simple_ref":
            L_bkg = lpyr.get_gband(L_bkg_pyr,bb)[1:2,:,:,:].clamp(min=0.01) # sustained, reference
            T = T_f / L_bkg
            R = R_f / L_bkg
        else:
            raise RuntimeError( f"Error: local adaptation {self.local_adapt} not supported" )

        return L_bkg, T, R

    def weber2log(self, W):
        # Convert Weber contrast
        #
        # W = (B-A)/A
        #
        # to log contrast
        #
        # G = log10( B/A );
        #
        return torch.log10(1.0 + W)

    def lp_norm(self, x, p, dim=0, normalize=True, keepdim=True):
        if dim is None:
            dim = 0

        if normalize:
            if isinstance(dim, tuple):
                N = 1.0
                for dd in dim:
                    N *= x.shape[dd]
            else:
                N = x.shape[dim]
        else:
            N = 1.0

        if isinstance( p, torch.Tensor ):
            # p is a Tensor if it is being optimized. In that case, we need the formula for the norm
            return safe_pow( torch.sum( safe_pow(x, p), dim=dim, keepdim=keepdim)/float(N), 1/p)
        else:
            return torch.norm(x, p, dim=dim, keepdim=keepdim) / (float(N) ** (1./p))

    # Return temporal filters
    # F[0] - Y sustained
    # F[1] - rg sustained
    # F[2] - yv sustained
    # F[3] - Y transient
    def get_temporal_filters(self, frames_per_s):

        N = int(math.ceil(0.250 * frames_per_s/2)*2)+1 # The length of the filter, always odd number
        N_omega = int(N/2)+1 # We need fewer freq coefficients as we use real FFT
        omega = torch.linspace( 0, frames_per_s/2, N_omega, device=self.device ).view(1,N_omega)

        R = torch.empty( (4, N_omega), device=self.device )
        # Sustained channels
        R[0:3,:] = torch.exp( -omega ** self.beta_tf[0:3].view(3,1) / self.sigma_tf[0:3].view(3,1) )  # Frequency-space response
        # Transient channel

        omega_bands = torch.as_tensor( [0., 5.], device=self.device )
        if self.temp_filter == "hp_trans":
            # high-pass transient channel
            R[3:4,:] = 1-R[0:1,:]
        else:
            R[3:4,:] = torch.exp( -(omega ** self.beta_tf[3] - omega_bands[1] ** self.beta_tf[3])**2  / self.sigma_tf[3] )  # Frequency-space response

        #r = torch.empty( (4, N), device=self.device )

        F = []
        if self.device.type == 'mps':
            # FFT operations not supported on MPS as of torch==2.1 (see https://github.com/pytorch/pytorch/issues/78044)
            R = R.cpu()

        for kk in range(4):
            # Must be executed once per each channel. For some reason, gives wrong results when run on the entire array
            if self.temp_filter == "grad_trans" and kk==3:
                r = torch.zeros( (N), device=self.device )
                r[0] = 1
                r[2] = -1
            else:
                r = torch.fft.fftshift( torch.real( torch.fft.irfft( R[kk,:], norm="backward", n=N ) ) ).to(self.device)
            F.append( r )

        return F, omega_bands

    def full_name(self):
        return "ColorVideoVDP"

    def quality_unit(self):
        return "JOD"

    def get_info_string(self):
        if self.display_name.startswith('standard_'):
            #append this if are using one of the standard displays
            standard_str = self.display_name
        else:
            standard_str = f'custom-display: {self.display_name}'

        if isinstance(self.display_photometry, tuple): # separate photometry for the test and reference
            L_black_test, L_refl_test = self.display_photometry[0].get_black_level()
            L_black_ref, L_refl_ref = self.display_photometry[1].get_black_level()
            return f'"{self.full_name()} v{self.version}, {self.pix_per_deg:.4g} [pix/deg], ' \
                f'Test: Lpeak={self.display_photometry[0].get_peak_luminance():.5g}, ' \
                f'Lblack={L_black_test:.4g}, Lrefl={L_refl_test:.4g} [cd/m^2]; '  \
                f'Reference: Lpeak={self.display_photometry[1].get_peak_luminance():.5g}, ' \
                f'Lblack={L_black_ref:.4g}, Lrefl={L_refl_ref:.4g} [cd/m^2]"' 
                
        else:
            L_black, L_refl = self.display_photometry.get_black_level()
            return f'"{self.full_name()} v{self.version}, {self.pix_per_deg:.4g} [pix/deg], ' \
                f'Lpeak={self.display_photometry.get_peak_luminance():.5g}, ' \
                f'Lblack={L_black:.4g}, Lrefl={L_refl:.4g} [cd/m^2], ({standard_str})"' 

    def write_features_to_json(self, stats, dest_fname):
        Q_per_ch = stats['Q_per_ch'] # quality per channel [cc,ff,bb]
        fmap = {}
        for key, value in stats.items():
            if not key in ["Q_per_ch", "heatmap"]:
                if isinstance(value, np.ndarray):
                    fmap[key] = value.tolist()
                else:
                    fmap[key] = value

        for cc in range(Q_per_ch.shape[1]): # for each temporal/chromatic channel
            for bb in range(Q_per_ch.shape[3]): # for each band
                fmap[f"t{cc}_b{bb}"] = Q_per_ch[:, cc,:,bb].tolist()

        with open(dest_fname, 'w', encoding='utf-8') as f:
            json.dump(fmap, f, ensure_ascii=False, indent=4)

    def save_to_config(self, fname, comment):
        # Save the current parameters to the given file
        assert fname.endswith('.json'), 'Please provide a .json file'
        parameters = utils.json2dict(self.parameters_file)
        for key in parameters:
            if isinstance(parameters[key], str):
                # strings remain the same
                continue
            elif isinstance(parameters[key], int):
                # integers are never trained
                #parameters[key] = getattr(self, key).item()
                continue
            elif isinstance(parameters[key], float):
                if torch.is_tensor(getattr(self, key)):
                    # np.float32 is not serializable
                    parameters[key] = np.float64(getattr(self, key).item())
                else:
                    parameters[key] = np.float64(getattr(self, key))
            elif isinstance(parameters[key], list):
                parameters[key] = list(getattr(self, key).detach().cpu().numpy().astype(np.float64))

        parameters['__comment'] = comment
        parameters['calibration_date'] = date.today().strftime('%d/%m/%Y')

        with open(fname, 'w') as f:
            json.dump(parameters, f, indent=4)


    # Export the visualization of distortions over time
    def export_distogram(self, stats, fname, jod_max=None, base_size=6):
        # Q_per_ch[batch,channel,frame,sp_band]
        Q_per_ch = torch.as_tensor( stats['Q_per_ch'], device=self.device )
        batch_no = Q_per_ch.shape[0]
        if batch_no != 1:
            raise vq_exception( 'Exporting distograms in batch mode is not supported' )
        ch_no = Q_per_ch.shape[1]

        is_image = (Q_per_ch.shape[2]==1)

        Q_per_ch[:,:,:,-1] *= self.baseband_weight[0:ch_no].view(-1,1)
        Q_per_ch *= self.get_ch_weights(ch_no)*ch_no
        dmap = (10. - self.met2jod(Q_per_ch)).cpu().numpy()

        # By default, the top of the colour scale is the largest difference in any
        # channel, band and frame (1 if there is none, to avoid dividing by 0)
        if jod_max is None:
            jod_max = float(dmap.max()) if dmap.max() > 0. else 1.

        dmap /= jod_max

        fps = stats['frames_per_second']
        t0 = stats.get('start_time', 0.) # Time of the first frame in s (>0 for temp_padding=='valid')
        # band_no = Q_per_ch.shape[3]
        frame_no = Q_per_ch.shape[2]
        rho_band = stats['rho_band']
        band_labels = [f"{val:.2f}" for val in np.flip(rho_band)[::2]]
        band_labels[0] = "BB"

        if not has_matplotlib:
            raise RuntimeError( 'matplotlib is missing. Please install it before exporting distograms.')

        fig, axs = plt.subplots(nrows=ch_no, figsize=(base_size*frame_no/60+1, base_size))

        ch_labels = ["A-sust", "RG", "YV", "A-trans"]
        cmap = plt.colormaps["plasma"]

        for kk in range(ch_no):
            dmap_ch = np.flip(np.transpose(dmap[0,kk,:,:].clip(0.,1.)),axis=0)
            # vmin/vmax: all channels use the colour bar's scale (dmap is already
            # divided by jod_max), not each channel's own min and max
            axs[kk].imshow(dmap_ch, cmap=cmap, aspect="auto", vmin=0., vmax=1. )
            axs[kk].set_ylabel( ch_labels[kk] )
            axs[kk].yaxis.set_major_locator(ticker.FixedLocator(range(0,len(band_labels)*2,2)))
            axs[kk].yaxis.set_minor_locator(ticker.MultipleLocator(1.0))
            axs[kk].set_yticklabels(band_labels)
            if kk==(ch_no-1) and not is_image:
                axs[kk].xaxis.set_major_formatter(lambda x, pos: str(int(round((t0 + x/fps)*1000))))
                axs[kk].set_xlabel( 'Time [ms]')
                axs[kk].xaxis.set_minor_locator(ticker.MultipleLocator(1.0))
            else:
                axs[kk].set_xticks([])

        if is_image:
            plt.subplots_adjust(bottom=0.1, right=0.5, top=0.9)
            cax = plt.axes([0.725, 0.1, 0.125, 0.8])
        else:
            plt.subplots_adjust(bottom=0.1, right=0.9, top=0.9)
            cax = plt.axes([0.925, 0.1, 0.025, 0.8])

        plt.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, jod_max), cmap=cmap), cax=cax, cmap=cmap)

        # fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=cmap),
        #             ax=axs[0], label="JODs")

        plt.savefig( fname, bbox_inches='tight' )
        plt.close(fig) # Otherwise, the figures accumulate in memory when processing many files

        # fig.show()
        # plt.waitforbuttonpress()

    # # Visualize the local contrast pyramid
    # def visualize_lpyr(self, test_cont, reference_cont, dim_order="BCFHW", frames_per_second=0, met_colorspace='DKLd65'):
    #     vid_source = video_source_array( test_cont, reference_cont, frames_per_second, dim_order=dim_order, display_photometry=self.display_photometry )
    #     vid_sz = vid_source.get_video_size() # H, W, F
    #     height, width, N_frames = vid_sz
    #     if self.lpyr is None or self.lpyr.W!=width or self.lpyr.H!=height:
    #         if self.contrast.startswith("weber"):
    #             self.lpyr = weber_contrast_pyr(width, height, self.pix_per_deg, self.device, contrast=self.contrast)
    #         elif self.contrast.startswith("log"):
    #             self.lpyr = log_contrast_pyr(width, height, self.pix_per_deg, self.device, contrast=self.contrast, lpyr_min_freq=self.lpyr_min_freq)
    #         else:
    #             raise RuntimeError( f"Unknown contrast {self.contrast}" )
    #     R = torch.empty((1, 6, 1, height, width), device=self.device)
    #     if self.contrast=="log":
    #         met_colorspace='logLMS_DKLd65'
    #     else:
    #         met_colorspace='DKLd65' # This metric uses DKL colourspace with d65 whitepoint
    #     R[:,0::2, :, :, :] = vid_source.get_test_frame(0, device=self.device, colorspace=met_colorspace)
    #     R[:,1::2, :, :, :] = vid_source.get_reference_frame(0, device=self.device, colorspace=met_colorspace)
    #     B_bands, L_bkg_pyr = self.lpyr.decompose(R[0,...])

    #     test_pyr = []
    #     ref_pyr = []
    #     for bb in range(self.lpyr.get_band_count()):  # For each spatial frequency band
    #         B_bb = self.lpyr.get_band(B_bands, bb)
    #         test_pyr.append(B_bb[0::2,...]) # Test
    #         ref_pyr.append(B_bb[1::2,...]) # Reference

    #     return test_pyr, ref_pyr

    # # Visualize the pyramids
    # def visualize_pyr(self, test_cont, reference_cont, dim_order="BCFHW", frames_per_second=0, keep_gaussian=False, met_colorspace='DKLd65'):
    #     vid_source = video_source_array( test_cont, reference_cont, frames_per_second, dim_order=dim_order, display_photometry=self.display_photometry )
    #     vid_sz = vid_source.get_video_size() # H, W, F
    #     height, width, N_frames = vid_sz
    #     if self.lpyr is None or self.lpyr.W!=width or self.lpyr.H!=height:
    #         self.lpyr = lpyr_dec_2(width, height, self.pix_per_deg, self.device, keep_gaussian=keep_gaussian)
    #     R = torch.empty((1, 6, 1, height, width), device=self.device)
    #     if self.contrast=="log":
    #         met_colorspace='logLMS_DKLd65'
    #     else:
    #         met_colorspace='DKLd65' # This metric uses DKL colourspace with d65 whitepoint
    #     R[:,0::2, :, :, :] = vid_source.get_test_frame(0, device=self.device, colorspace=met_colorspace)
    #     R[:,1::2, :, :, :] = vid_source.get_reference_frame(0, device=self.device, colorspace=met_colorspace)

    #     _, _ = self.lpyr.decompose(R[0,...])

    #     return self.lpyr

    # # Visualize the color-encoded frame
    # def visualize_encoded_frame(self, test_cont, reference_cont, dim_order="BCFHW", frames_per_second=0, keep_gaussian=False, met_colorspace='DKLd65'):
    #     vid_source = video_source_array( test_cont, reference_cont, frames_per_second, dim_order=dim_order, display_photometry=self.display_photometry )
    #     vid_sz = vid_source.get_video_size() # H, W, F
    #     height, width, N_frames = vid_sz
    #     if self.lpyr is None or self.lpyr.W!=width or self.lpyr.H!=height:
    #         self.lpyr = lpyr_dec_2(width, height, self.pix_per_deg, self.device, keep_gaussian=keep_gaussian)
    #     R = torch.empty((1, 6, 1, height, width), device=self.device)
    #     if self.contrast=="log":
    #         met_colorspace='logLMS_DKLd65'
    #     else:
    #         met_colorspace='DKLd65' # This metric uses DKL colourspace with d65 whitepoint
    #     R[:,0::2, :, :, :] = vid_source.get_test_frame(0, device=self.device, colorspace=met_colorspace)
    #     R[:,1::2, :, :, :] = vid_source.get_reference_frame(0, device=self.device, colorspace=met_colorspace)

    #     return R[0,...]


register_metric( cvvdp )

class cvvdp_0_5_8(cvvdp):
    def __init__(self, config_paths=[], **kwargs):
        path = os.path.join(os.path.dirname(__file__), "vvdp_data", 'cvvdp_parameters-0_5_8.json' )
        # Do not modify the list passed by the caller (or the default argument)
        super().__init__(**kwargs, config_paths=[path] + list(config_paths))

register_metric( cvvdp_0_5_8 )
