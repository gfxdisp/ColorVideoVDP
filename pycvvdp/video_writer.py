import numpy as np
import ffmpeg
import imageio.v2 as iio

class VideoWriter:

    """
    fps - frames per second
    hdr_mode - encode HDR movie
    codec - 'vp9' (works with Chrome) or 'h265' (everything else) - currently used only in the HDR mode
    """
    def __init__(self, fname, fps=24, hdr_mode=False, codec='h265', verbose=False):
        self.fname = fname
        self.fps = fps
        self.verbose = verbose
        self.hdr_mode = hdr_mode
        self.process = None
        #self.bit_depth = 10
        self.codec = codec


    """
    Write a frame stored as numpy WxHxC matrix to a video file. The frame must be in the right, display-encoded colour space:
    BT.709 + sRGB nonlinearity for SDR
    BT.2020 + PQ for HDR
    """
    def write_frame_rgb(self, rgb):
        H, W, C = rgb.shape
        if C == 1:
            rgb = np.concatenate([rgb]*3, -1)

        if self.process is None:
            if self.hdr_mode:
                if self.codec == 'h265':
                    self.process = (ffmpeg
                            .input('pipe:', format='rawvideo', pix_fmt='rgb48le', s='{}x{}'.format(W, H), r=self.fps, colorspace="bt2020nc", color_primaries="bt2020", color_trc="smpte2084")
                            # Set the RGB->YUV matrix explicitly; since ffmpeg 8 the default is BT.601, which does not match the BT.2020 tag
                            .filter('scale', in_range='pc', out_range='tv', out_color_matrix='bt2020')
                            .output(self.fname, pix_fmt='yuv420p10le', crf=12, vcodec='libx265', **{'x265-params': 'hdr-opt=1:repeat-headers=1:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:master-display=G(0,0)B(0,0)R(0,0)WP(0,0)L(0,0):max-cll=0,0'} )
                            .overwrite_output()
                            .global_args( '-loglevel', 'info' if self.verbose else 'warning')
                            .global_args( '-hide_banner')
                            .global_args( '-preset', 'fast' )
                            .run_async(pipe_stdin=True, quiet=not self.verbose)
                            )
                elif self.codec == 'vp9':
                    self.process = (ffmpeg
                            .input('pipe:', format='rawvideo', pix_fmt='rgb48le', s='{}x{}'.format(W, H), r=self.fps, colorspace="bt2020nc", color_primaries="bt2020", color_trc="smpte2084")
                            .filter('scale', in_range='pc', out_range='tv', out_color_matrix='bt2020')
                            .output(self.fname, pix_fmt='yuv420p10le', crf=10, vcodec='libvpx-vp9', **{'color_primaries': '9', 'color_trc': '16', 'colorspace': '9', 'color_range': '1', 'profile:v': '2' , 'preset': 'fast', 'b:v': '0' } )
                            .overwrite_output()
                            .global_args( '-hide_banner')
                            .global_args( '-preset', 'fast' )
                            .global_args( '-loglevel', 'info' if self.verbose else 'quiet')
                            .run_async(pipe_stdin=True)
                            )
                else:
                    raise RuntimeError( 'Unknown codec' )
            else:
                self.process = (ffmpeg
                        .input('pipe:', format='rawvideo', pix_fmt='rgb24', s='{}x{}'.format(W, H), r=self.fps)
                        # BT.709 RGB->YUV matrix and tags, so players and video_reader decode with the same matrix
                        .filter('scale', in_range='pc', out_range='tv', out_color_matrix='bt709')
                        .filter('setparams', range='limited', color_primaries='bt709', color_trc='iec61966-2-1', colorspace='bt709')
                        # .output(self.fname, pix_fmt='yuv420p', **{ "c:v": "mpeg4", "qscale:v": "3" } ) #format='mp4', crf=10
                        .output(self.fname, pix_fmt='yuv420p', crf=10, **{ "c:v": "libx264" } ) #format='mp4', crf=10
                        .overwrite_output()
                        .global_args( '-hide_banner')
                        .global_args( '-loglevel', 'info' if self.verbose else 'quiet')
                        .run_async(pipe_stdin=True)
                )


        #ffmpeg.compile(self.process)

        if self.hdr_mode:
            self.process.stdin.write(
                (np.clip(rgb, 0.0, 1.0) * (2**16-1)).astype(np.uint16).tobytes()
                )
        else:
            if rgb.dtype == np.uint8:
                self.process.stdin.write( rgb.tobytes() )
            else:
                self.process.stdin.write(
                    (np.clip(rgb, 0.0, 1.0) * 255.0)
                    .astype(np.uint8)
                    .tobytes()
                )

    # Delete or close if program was interrupted
    def __del__(self):
        self.close()

    def close(self):
        if not self.process is None:
            self.process.stdin.close()
            self.process.wait()
            self.process = None

    def __enter__(self):
        return self

    def __exit__(self, type, value, tb):
        self.close()



class ImageWriter:

    def __init__(self, fname, verbose=False):
        self.fname = fname
        self.verbose = verbose

    """
    Write a frame stored as numpy WxHxC matrix to an image file. The frame must be in the right, display-encoded colour space:
    BT.709 + sRGB nonlinearity for SDR
    BT.2020 + PQ for HDR
    """
    def write_frame_rgb(self, rgb):
        if rgb.dtype != np.uint8:
            rgb = (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
        iio.imwrite(self.fname, rgb)

    # Delete or close if program was interrupted
    def __del__(self):
        self.close()

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, type, value, tb):
        self.close()
