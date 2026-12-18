import abc

from pycvvdp.display_model import vvdp_display_photometry
from pycvvdp.video_source import video_source_array
from pycvvdp.vq_exception import vq_exception

# A base class for the video quality metrics

class vq_metric:

    '''
    test_cont and reference_cont can be either numpy arrays or PyTorch tensors with images or video frames.
        Depending on the display model (display_photometry), the pixel values should be either display encoded, or absolute linear.
        The two supported datatypes are float16 and uint8.
    dim_order - a string with the order of dimensions of test_cont and reference_cont. The individual characters denote
        B - batch
        C - color channel
        F - frame
        H - height
        W - width
        Examples: "HW" - gray-scale image (row-major pixel order); "HWC" - color image; "FCHW" - color video
        The default order is "BCFHW". The processing can be a bit faster if data is provided in that order.
    frame_padding - deprecated and ignored. Kept only for backward compatibility. Metrics that need temporal padding
        (e.g. cvvdp) set its type with the `temp_padding` argument of their constructor.
    '''
    def predict(self, test_cont, reference_cont, dim_order="BCFHW", frames_per_second=0, frame_padding=None):

        test_vs = video_source_array( test_cont, reference_cont, frames_per_second, dim_order=dim_order, display_photometry=self.display_photometry )

        return self.predict_video_source(test_vs)

    '''
    The same as `predict` but takes as input video_source_* object instead of Numpy/Pytorch arrays.
    '''
    @abc.abstractmethod
    def predict_video_source(self, vid_source, frame_padding="replicate"):
        pass

    # @abc.abstractmethod
    # def short_name(self):
    #     pass

    @abc.abstractmethod
    def quality_unit(self):
        pass

    def get_info_string(self):
        return None

    def set_display_model(self, display_name="standard_4k", display_photometry=None, display_geometry=None, config_paths=[]):
        if display_photometry is None:
            from pycvvdp.display_model import vvdp_display_photometry
            self.display_photometry = vvdp_display_photometry.load(display_name, config_paths)
            self.display_name = display_name
        else:
            self.display_photometry = display_photometry
            self.display_name = "unspecified"

        if display_geometry is None:
            from pycvvdp.display_model import vvdp_display_geometry
            self.display_geometry = vvdp_display_geometry.load(display_name, config_paths)
        else:
            self.display_geometry = display_geometry


    '''
    Set the base name and path for any extra debugging info or outputs that a metric may produce.
    '''
    def set_base_fname( self, base_fname ):
        self.base_fname = base_fname

    '''
    Some metrics can be switched between training and inference modes.
    '''
    def train(self, do_training=True):
        pass

    def short_name(self):
        # Class name but '-' instead of '_'
        return self.__class__.__name__.replace('_', '-')

    def export_distogram(self, stats, fname, jod_max=None, base_size=6):
        raise vq_exception( f'Metric {self.short_name()} cannot generate distograms' )


vq_metric_dict = dict()

def register_metric( metric_class ):
    vq_metric_dict[metric_class.__name__] = metric_class
