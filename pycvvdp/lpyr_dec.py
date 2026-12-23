# Decimated Laplacian Pyramid
from functools import cache
import torch
import torch.nn.functional as Func
import numpy as np
#import sys
import math

from pycvvdp.vq_exception import vq_exception

def ceildiv(a, b):
    return -(-a // b)

# Decimated Laplacian pyramid
class lpyr_dec():

    # lpyr_min_freq - the lowest frequency (in cpd) of the pyramid bands. The bands with the peak frequency below that value are merged into the base band.
    def __init__(self, W, H, ppd, device, padding_type='zero', padding_value=0.0001, old_band_peaks=False, lpyr_min_freq=0.2):
        self.device = device
        self.lpyr_min_freq = lpyr_min_freq
        self.ppd = ppd
        self.W = W
        self.H = H
        self.padding_type = padding_type
        self.padding_value = padding_value

        assert padding_type in ['zero', 'valid', 'symmetric']

        if padding_type=='valid':
            # The baseband must be at least 9x9 to support the kernel
            max_levels = int(np.floor(np.log2(min(self.H, self.W)/9)))
        else:
            max_levels = int(np.floor(np.log2(min(self.H, self.W))))-1

        if old_band_peaks:
            # There is a small inaccuracy in how the band peaks were computed in before v0.6.0
            bands = np.concatenate([[1.0], np.power(2.0, -np.arange(0.0,max_levels)) * 0.3228], 0) * self.ppd/2.0 
        else:
            # Precomputed peaks of the Laplacian pyramid. Those should be more accurate then the ones from the original paper as they
            # properly cascade the low-pass filters
            freq_peaks = [0.5, 0.122559, 0.0585938, 0.0290527, 0.0144043, 0.00732422, 0.00366211, 0.00170898, 0.000976562]
            max_levels = min( max_levels, len(freq_peaks)-1 ) # -1 as the last entry is the base band
            bands = np.array( freq_peaks[0:(max_levels+1)] ) * self.ppd 

        invalid_bands = np.argwhere(bands <= self.lpyr_min_freq)
        if old_band_peaks:
            # The rule used before v0.6.0: keep the first band at or below min_freq and one more band (the base band)
            max_band = min(int(invalid_bands[0][0])+1, max_levels) if len(invalid_bands)>0 else max_levels
        else:
            max_band = int(invalid_bands[0][0])-1 if len(invalid_bands)>0 else max_levels

        if max_band<1:
            raise vq_exception( "The Nyquist frequency of the image is too small. Check whether the pixels_per_degree parameter is correct." )
        
        self.height = max_band+1 # +1 to accommodate the base band
        self.band_freqs = bands[:self.height]

        # self.pyr_shape = self.height * [None] # shape (W,H) of each level of the pyramid
        # self.pyr_ind = self.height * [None]   # index to the elements at each level


    def get_freqs(self):
        return self.band_freqs

    def get_band_count(self):
        return self.height

    def get_band(self, bands, band):
        if band == 0 or band == (len(bands)-1):
            band_mul = 1.0
        else:
            band_mul = 2.0

        return bands[band] * band_mul

    def set_band(self, bands, band, data):
        if band == 0 or band == (len(bands)-1):
            band_mul = 1.0
        else:
            band_mul = 2.0

        bands[band] = data / band_mul

    def get_gband(self, gbands, band):
        return gbands[band]

    # def get_gband_count(self):
    #     return self.height #len(gbands)

    # def clear(self):
    #     for pyramid in self.P:
    #         for level in pyramid:
    #             # print ("deleting " + str(level))
    #             del level

    def decompose(self, image):
        # assert len(image.shape)==4, "NCHW (C==1) is expected, got " + str(image.shape)
        # assert image.shape[-2] == self.H
        # assert image.shape[-1] == self.W

        # self.image = image

        return self.laplacian_pyramid_dec(image, self.height)

    def reconstruct(self, bands):
        img = bands[-1]

        for i in reversed(range(0, len(bands)-1)):
            img = self.gausspyr_expand(img, [bands[i].shape[-2], bands[i].shape[-1]])
            img += bands[i]

        return img

    def laplacian_pyramid_dec(self, image, levels = -1, kernel_a = 0.4):
        gpyr = self.gaussian_pyramid_dec(image, levels, kernel_a)

        height = len(gpyr)
        if height == 0:
            return []

        lpyr = []
        for i in range(height-1):
            layer = gpyr[i] - self.gausspyr_expand(gpyr[i+1], [gpyr[i].shape[-2], gpyr[i].shape[-1]], kernel_a)
            lpyr.append(layer)

        lpyr.append(gpyr[height-1])

        # print("laplacian pyramid summary:")
        # print("self.height = %d" % self.height)
        # print("height      = %d" % height)
        # print("len(lpyr)   = %d" % len(lpyr))
        # print("len(gpyr)   = %d" % len(gpyr))
        # sys.exit(0)

        return lpyr, gpyr

    def interleave_zeros_and_pad(self, x, exp_size, dim):
        new_shape = [*x.shape]
        new_shape[dim] = exp_size[dim]+4
        z = torch.zeros( new_shape, dtype=x.dtype, device=x.device)
        odd_no = (exp_size[dim]%2)
        if dim==-2:
            z[...,2:-2:2,:] = x
            z[...,0,:] = x[...,0,:]
            z[...,-2+odd_no,:] = x[...,-1,:]
        elif dim==-1:
            z[...,:,2:-2:2] = x
            z[...,:,0] = x[...,:,0]
            z[...,:,-2+odd_no] = x[...,:,-1]
        else:
            assert False, "Wrong dimension"

        return z

    def gaussian_pyramid_dec(self, image, levels = -1, kernel_a = 0.4):

        default_levels = int(np.floor(np.log2(min(image.shape[-2], image.shape[-1]))))

        if levels == -1:
            levels = default_levels
        if levels > default_levels:
            raise Exception("Too many levels (%d) requested. Max is %d for %s" % (levels, default_levels, image.shape))

        res = [image]

        for i in range(1, levels):
            res.append(self.gausspyr_reduce(res[i-1], kernel_a))

        return res


    def sympad(self, x, padding, axis):
        if padding == 0:
            return x
        else:
            beg = torch.flip(torch.narrow(x, axis, 0,        padding), [axis])
            end = torch.flip(torch.narrow(x, axis, -padding, padding), [axis])

            return torch.cat((beg, x, end), axis)

    @cache
    def get_kernels( self, kernel_a = 0.4, device=None, dtype=torch.float32 ):

        K = torch.tensor([0.25 - kernel_a/2.0, 0.25, kernel_a, 0.25, 0.25 - kernel_a/2.0], device=device, dtype=dtype)
        self.K_vert = torch.reshape(K, (1, 1, K.shape[0], 1))
        self.K_horiz = torch.reshape(K, (1, 1, 1, K.shape[0]))
        # self.K_ch_dim = ch_dim
        return self.K_vert, self.K_horiz        

    def gausspyr_reduce(self, x, kernel_a = 0.4):

        K_vert, K_horiz = self.get_kernels( kernel_a, device=x.device, dtype=x.dtype )

        # Simple, but much slower
        # x_padded = Func.pad(x, (2, 2, 2, 2), mode='constant', value=self.padding_value)
        # H, W = x_padded.shape[-2], x_padded.shape[-1]
        # y_c = Func.conv2d(x_padded.view(-1,1,H,W), K_vert*K_horiz, stride=(2,2), )
        # y = y_c.view( x.shape[0:-2] + y_c.shape[-2:] )

        H, W = x.shape[-2], x.shape[-1]
        x_ch = x.view(-1,1,H,W) # So that we can handle batches

        if self.padding_type=='zero' or self.padding_type=='valid':  
            y_a = Func.conv2d(x_ch, K_vert, stride=(2,1), padding=(2,0))
            y = Func.conv2d(y_a, K_horiz, stride=(1,2), padding=(0,2))
        # elif self.padding_type=='valid':  
        #     y_a = Func.conv2d(x_ch, K_vert, stride=(2,1), padding=0)
        #     y = Func.conv2d(y_a, K_horiz, stride=(1,2), padding=0)
        #     # y = Func.pad(y_np, (2, 2, 2, 2), mode='constant', value=0)
        else: # 'symmetric (v0.4 padding)
            # Symmetric padding 
            y_a = Func.conv2d(x_ch, K_vert, stride=(2,1), padding=(2,0))
            y_a[...,0,:] += x_ch[...,0,:]*K_vert[...,1,0] + x_ch[...,1,:]*K_vert[...,0,0]   # First row
            if (x.shape[-2] % 2)==1: # odd number of rows
                y_a[...,-1,:] += x_ch[...,-1,:]*K_vert[...,3,0] + x_ch[...,-2,:]*K_vert[...,4,0]  # Last row
            else: # even number of rows
                y_a[...,-1,:] += x_ch[...,-1,:]*K_vert[...,4,0]  # Last row
            
            y = Func.conv2d(y_a, K_horiz, stride=(1,2), padding=(0,2))
            # Symmetric padding 
            y[...,:,0] += y_a[...,:,0]*K_horiz[...,0,1] + y_a[...,:,1]*K_horiz[...,0,0]
            if (x.shape[-1] % 2)==1: # odd number of columns
                y[...,:,-1] += y_a[...,:,-1]*K_horiz[...,0,3] + y_a[...,:,-2]*K_horiz[...,0,4]
            else: # even number of columns
                y[...,:,-1] += y_a[...,:,-1]*K_horiz[...,0,4] 

        H = y.shape[-2]
        return y.view( x.shape[0:-2] + (H,-1) ) # Restore the batch dimensions
    
    # This function is (a bit) faster
    def gausspyr_expand(self, x, sz = None, kernel_a = 0.4):
        if sz is None:
            sz = [x.shape[-2]*2, x.shape[-1]*2]

        H, W = x.shape[-2], x.shape[-1]        
        x_ch = x.view(-1,1,H,W) # So that we can handle batches

        K_vert, K_horiz = self.get_kernels( kernel_a, device=x.device, dtype=x.dtype )

        if self.padding_type=='symmetric': # (v0.4)
            y_a = self.interleave_zeros_and_pad(x_ch, dim=-2, exp_size=sz)
            H, W = y_a.shape[-2], y_a.shape[-1]        
            y_a = Func.conv2d(y_a, K_vert*2)        
            y   = self.interleave_zeros_and_pad(y_a, dim=-1, exp_size=sz)
            y = Func.conv2d(y, K_horiz*2)
        else: # 'zero' or 'valid'
            y_a = Func.conv_transpose2d(x_ch, K_vert*2, stride=(2,1), padding=(2,0), output_padding=(1,0))[:,:,0:sz[0],:]
            y = Func.conv_transpose2d(y_a, K_horiz*2, stride=(1,2), padding=(0,2), output_padding=(0,1))[:,:,:,0:sz[1]]

        H = y.shape[-2]
        return y.view( x.shape[0:-2] + (H,-1) ) # Restore the batch dimensions

    def interleave_zeros(self, x, dim):
        z = torch.zeros_like(x, device=self.device)
        if dim==2:
            return torch.cat([x,z],dim=3).view(x.shape[0], x.shape[1], 2*x.shape[2],x.shape[3])
        elif dim==3:
            return torch.cat([x.permute(0,1,3,2),z.permute(0,1,3,2)],dim=3).view(x.shape[0], x.shape[1], 2*x.shape[3],x.shape[2]).permute(0,1,3,2)



# Decimated Laplacian pyramid with a bit better interface - stores all bands within the object. Currently used for the heatmap
class lpyr_dec_heatmap(lpyr_dec):

    def __init__(self, W, H, ppd, device, keep_gaussian=False, padding_type='zero', old_band_peaks=False, lpyr_min_freq=0.2):
        super().__init__(W, H, ppd, device, padding_type=padding_type, old_band_peaks=old_band_peaks, lpyr_min_freq=lpyr_min_freq)
        self.keep_gaussian=keep_gaussian

        self.lbands = [None] * (self.height) # Laplacian pyramid bands
        if self.keep_gaussian:
            self.gbands = [None] * (self.height) # Gaussian pyramid bands

    def get_lband(self, band):
        if band == 0 or band == (len(self.lbands)-1):
            band_mul = 1.0
        else:
            band_mul = 2.0

        return self.lbands[band] * band_mul

    def set_lband(self, band, data):
        if band == 0 or band == (len(self.lbands)-1):
            band_mul = 1.0
        else:
            band_mul = 2.0

        self.lbands[band] = data / band_mul

    def get_gband(self, band):
        return self.gbands[band]

    def decompose(self, image): 
        return self.laplacian_pyramid_dec(image, self.height)

    def reconstruct(self):
        img = self.lbands[-1]

        for i in reversed(range(0, len(self.lbands)-1)):
            img = self.gausspyr_expand(img, [self.lbands[i].shape[-2], self.lbands[i].shape[-1]])
            img += self.lbands[i]

        return img

    def laplacian_pyramid_dec(self, image, levels = -1, kernel_a = 0.4):
        gpyr = self.gaussian_pyramid_dec(image, levels, kernel_a)

        height = len(gpyr)
        if height == 0:
            return

        lpyr = []
        for i in range(height-1):
            layer = gpyr[i] - self.gausspyr_expand(gpyr[i+1], [gpyr[i].shape[-2], gpyr[i].shape[-1]], kernel_a)
            lpyr.append(layer)

        lpyr.append(gpyr[height-1])
        self.lbands = lpyr

        if self.keep_gaussian:
            self.gbands = gpyr

        return lpyr, gpyr

# This pyramid computes and stores contrast during decomposition, improving performance and reducing memory consumption
class weber_contrast_pyr(lpyr_dec):

    def __init__(self, W, H, ppd, device, contrast, padding_type='zero', old_band_peaks=False, lpyr_min_freq=0.2):
        super().__init__(W, H, ppd, device, padding_type=padding_type, old_band_peaks=old_band_peaks, lpyr_min_freq=lpyr_min_freq)
        self.contrast = contrast

    def decompose(self, image):
        levels = self.height
        kernel_a = 0.4
        gpyr = self.gaussian_pyramid_dec(image, levels, kernel_a)

        height = len(gpyr)
        if height == 0:
            return []

        lpyr = []
        L_bkg_pyr = []
        for i in range(height):
            is_baseband = (i==(height-1))

            if is_baseband:
                layer = gpyr[i]
                if self.contrast.endswith('ref'):
                    L_bkg = torch.clamp(gpyr[i][...,1:2,:,:,:], min=0.01)
                else:
                    # The sustained channels use the mean over the image as the background. Otherwise, they would be divided by itself and the contrast would be 1.
                    L_bkg = torch.mean(torch.clamp(gpyr[i][...,0:2,:,:,:], min=0.01), dim=[-1, -2], keepdim=True)
            else:
                # if self.padding_type == 'valid':
                #     # Because 'valid' shrinks the subbands, we need  to shrink the image
                #     gpyr[i] = gpyr[i][...,2:(gpyr[i].shape[-2]-2), 2:(gpyr[i].shape[-1]-2)]

                glayer_ex = self.gausspyr_expand(gpyr[i+1], [gpyr[i].shape[-2], gpyr[i].shape[-1]], kernel_a)
                layer = gpyr[i] - glayer_ex 
                if self.padding_type == 'valid': # Remove all values affected by the edge
                    layer[...,:,0:4] = 0
                    layer[...,:,-4:] = 0
                    layer[...,0:4,4:-4] = 0
                    layer[...,-4:,4:-4] = 0

                # Order: test-sustained-Y, ref-sustained-Y, test-rg, ref-rg, test-yv, ref-yv, test-transient-Y, ref-transient-Y
                # L_bkg is set to ref-sustained
                if self.contrast == 'weber_g1_ref':
                    L_bkg = torch.clamp(glayer_ex[...,1:2,:,:,:], min=0.01)
                elif self.contrast == 'weber_g1':
                    L_bkg = torch.clamp(glayer_ex[...,0:2,:,:,:], min=0.01)
                elif self.contrast == 'weber_g0_ref':
                    L_bkg = torch.clamp(gpyr[i][...,1:2,:,:,:], min=0.01)
                else:
                    raise RuntimeError( f"Contrast {self.contrast} not supported")

            if L_bkg.shape[-4]==2: # If L_bkg NOT identical for the test and reference images
                contrast = torch.empty_like(layer)
                contrast[...,0::2,:,:,:] = torch.clamp(torch.div(layer[...,0::2,:,:,:], L_bkg[...,0:1,:,:,:]), max=1000.0)
                contrast[...,1::2,:,:,:] = torch.clamp(torch.div(layer[...,1::2,:,:,:], L_bkg[...,1:2,:,:,:]), max=1000.0)
            else:
                contrast = torch.clamp(torch.div(layer, L_bkg), max=1000.0)

            lpyr.append(contrast)
            L_bkg_pyr.append(torch.log10(L_bkg))

        # L_bkg_bb = gpyr[height-1][...,0:2,:,:,:]
        # lpyr.append(gpyr[height-1]) # Base band
        # L_bkg_pyr.append(L_bkg_bb) # Base band

        return lpyr, L_bkg_pyr


# This pyramid computes and stores contrast during decomposition, improving performance and reducing memory consumption
class log_contrast_pyr(lpyr_dec):

    def __init__(self, W, H, ppd, device, contrast, lpyr_min_freq=0.2):
        super().__init__(W, H, ppd, device, lpyr_min_freq=lpyr_min_freq)
        self.contrast = contrast

        # Assuming D65, there is a linear mapping from log10(L)+log10(M) to log10-luminance
        lms_d65 = [0.7347, 0.3163, 0.0208]
        self.a = 0.5
        self.b = math.log10(lms_d65[0]) - math.log10(lms_d65[1]) + math.log10(lms_d65[0]+lms_d65[1])

    def decompose(self, image):
        levels = self.height
        kernel_a = 0.4
        gpyr = self.gaussian_pyramid_dec(image, levels, kernel_a)

        height = len(gpyr)
        if height == 0:
            return []

        lpyr = []
        L_bkg_pyr = []
        for i in range(height):
            is_baseband = (i==(height-1))

            if is_baseband:
                contrast = gpyr[i]
                L_bkg = self.a * (gpyr[i][...,0:2,:,:,:] - self.b)
            else:
                glayer_ex = self.gausspyr_expand(gpyr[i+1], [gpyr[i].shape[-2], gpyr[i].shape[-1]], kernel_a)
                contrast = gpyr[i] - glayer_ex

                # Order: test-sustained-Y, ref-sustained-Y, test-rg, ref-rg, test-yv, ref-yv, test-transient-Y, ref-transient-Y
                # Mapping from log10(L) + log10(M) to log10(L+M)
                L_bkg = self.a * (glayer_ex[...,0:2,:,:,:] - self.b)

            lpyr.append(contrast)
            L_bkg_pyr.append(L_bkg)


        return lpyr, L_bkg_pyr


    


# if __name__ == '__main__':

#     device = torch.device('cuda:0')

#     torch.set_printoptions(precision=2, sci_mode=False, linewidth=300)

#     image = torch.tensor([
#         [ 1,  2,  3,  4,  5,  6,  7,  8],
#         [11, 12, 13, 14, 15, 16, 17, 18],
#         [21, 22, 23, 24, 25, 26, 27, 28],
#         [31, 32, 33, 34, 35, 36, 37, 38],
#         [41, 42, 43, 44, 45, 46, 47, 48],
#         [51, 52, 53, 54, 55, 56, 57, 58],
#         [61, 62, 63, 64, 65, 66, 67, 68],
#         [71, 72, 73, 74, 75, 76, 77, 78],
#         ], dtype=torch.float32, device=device)

#     image = image.repeat((16, 16))
#     # image = torch.cat((image, image, image), axis = -1)
#     # image = torch.cat((image, image, image), axis = -2)

#     ppd = 50

#     im_tensor = image.view(1, 1, image.shape[-2], image.shape[-1])

#     lp = fvvdp_lpyr_dec_fast(im_tensor.shape[-2], im_tensor.shape[-1], ppd, device)
#     lp_old = fvvdp_lpyr_dec(im_tensor.shape[-2], im_tensor.shape[-1], ppd, device)

#     lpyr, gpyr = lp.decompose( im_tensor )
#     lpyr_2, gpyr_2 = lp_old.decompose( im_tensor )

#     for li in range(lp.get_band_count()):
#         E = Func.mse_loss(lp.get_band(lpyr, li), lp_old.get_band(lpyr_2, li))
#         print( "Level {}, MSE={}".format(li, E))

#     import torch.utils.benchmark as benchmark

#     t0 = benchmark.Timer(
#         stmt='lp.decompose( im_tensor )',
#         setup='',
#         globals={'im_tensor': im_tensor, 'lp': lp})

#     t1 = benchmark.Timer(
#         stmt='lp_old.decompose( im_tensor )',
#         setup='',
#         globals={'im_tensor': im_tensor, 'lp_old': lp_old})

#     print("New pyramid")
#     print(t0.timeit(30))

#     print("Old pyramid")
#     print(t1.timeit(30))

#     # print("----Gaussian----")
#     # for gi in range(lp.get_band_count()):
#     #     print(lp.get_gband(gpyr, gi))

#     # print("----Laplacian----")
#     # for li in range(lp.get_band_count()):
#     #     print(lp.get_band(lpyr, li))
