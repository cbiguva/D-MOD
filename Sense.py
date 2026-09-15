import torch
import torch.fft
import torch.nn as nn
from cg import cg_block
import numpy as np
import sigpy as sp
from sigpy import mri
   

class sense(nn.Module):
    def __init__(self,iter=10):
        super().__init__()
        
        gpu=torch.device('cuda')
        self.cg = cg_block(iter, 1e-2)
        

    def forward(self,img,csm,msk):
        img = cdata(img)
        A   = cdata(csm)
        msk = cdata(msk)

        imgs =torch.matmul(A, img)
        ksp = fftnd(imgs,axes=[0,1])
        ksp = ksp*msk
        return cdata_inv(ksp)
        
    def AHb(self,ksp,csm):
        ksp = cdata(ksp)
        csm = cdata(csm)
        AH = csm.conj().transpose(-2, -1)
        mcimg = ifftnd(ksp,axes=[0,1])
        img = torch.matmul(AH, mcimg)
        
        return cdata_inv(img)
    
    def AHA(self,img,csm,msk):
        # img = cdata(img)
        A   = cdata(csm)
        msk = cdata(msk)
        
        AH = A.conj().transpose(-2, -1)
        
        imgs =torch.matmul(A, img)
        ksp = fftnd(imgs,axes=[0,1])
        usksp = ksp*msk
        mcimg = ifftnd(usksp,axes=[0,1])
        AHAx=torch.matmul(AH, mcimg)
        
        return AHAx
    
    def inv(self,rhs,x0,eta2,sigma_t2,csm,msk):
        rhs = cdata(rhs)
        x0 = cdata(x0)

        lhs = lambda x: (self.AHA(x,csm,msk)/eta2) + (x/sigma_t2) #minimum energy prior
        out = self.cg(lhs,rhs,x0)
        
        return cdata_inv(out)
        
    def PCnoise(self, data, eta, sigma_t, msk) -> torch.Tensor:

        """
            Implements (A^T A/eta^2 + (1/sigma_t^2) I)^(-1/2) in Fourier domain.
        """
        data = cdata(data)
        msk = cdata(msk[:,0,...].unsqueeze(1))
        
        Y = fftnd(data, axes=[0,1])

        w = msk / (eta**2) + 1.0 / (sigma_t**2)
        w = torch.sqrt(1/w)

        Y_hat = Y * w

        X = ifftnd(Y_hat, axes=[0,1])
        
        return cdata_inv(X)

def ifftnd(kspace, axes=[-1]):
    gpu=torch.device('cuda')
    if axes is None:
        axes = range(kspace.ndim)
        
    img = torch.fft.fftshift(torch.fft.ifftn(torch.fft.ifftshift(kspace, dim=axes), dim=axes, norm="ortho"), dim=axes)
    
    return img


def fftnd(img, axes=[-1]):
    gpu=torch.device('cuda')
    if axes is None:
        axes = range(img.ndim)
        
    kspace = torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(img, dim=axes), dim=axes,norm='ortho'), dim=axes)
    
    return kspace

def cdata(data):
    ''' 
    input.shape = B, C, H, W
    output.shape = H, W, C, B
    '''
    assert data.ndim == 4, f"Expected 4D tensor, got {data.shape}"
    return data.permute(2,3,1,0)

def cdata_inv(data):
    ''' 
    input.shape = H, W, C, B
    output.shape = B, C, H, W
    '''
    assert data.ndim == 4, f"Expected 4D tensor, got {data.shape}"
    return data.permute(3, 2, 0, 1)