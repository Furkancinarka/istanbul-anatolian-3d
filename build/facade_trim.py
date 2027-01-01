"""Trims neighbouring walls and sky from the edges of five pictures of the facade library. Run once, right after facade_lib.py."""
import cv2,os
from common import *
for n,l,r in((99,0,.09),(48,.09,0),(73,.30,0),(108,0,.18),(114,.08,0)):      # picture number, share cut left, share cut right
    f=os.path.join(OUT,'f',f'l{n//16}.webp'); a=cv2.imread(f); k=n%16; y,x=k//4*512,k%4*512; c=a[y:y+512,x:x+512]
    a[y:y+512,x:x+512]=cv2.resize(c[:,int(512*l):int(512*(1-r))],(512,512),interpolation=cv2.INTER_CUBIC); cv2.imwrite(f,a,[cv2.IMWRITE_WEBP_QUALITY,88])
