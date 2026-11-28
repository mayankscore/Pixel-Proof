"""Face-aware vision models and adversarial image shielding implementation."""

import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import onnx
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from onnx2torch import convert
from transformers import CLIPVisionModelWithProjection

CACHE = os.getenv("HF_HUB_CACHE", r"D:\HuggingFace_Models\hub")
# Presets control perturbation size, update scale, optimization steps, and face weighting.
PRESETS = {"low":(4,1.5,5,.15,.75),"medium":(6,2,7,.20,.70),"high":(8,2.5,10,.25,.65)}

class Vision:
    """Load face detection/recognition and CLIP models, then create face-aware image perturbations."""
    def __init__(self):
        # Select accelerated execution when CUDA is available and otherwise fall back to CPU.
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        def weights(kind):
            return hf_hub_download("immich-app/buffalo_l",kind+"/model.onnx",cache_dir=CACHE)
        # Load ONNX face detection and recognition models used to locate and identify faces.
        self.detector = ort.InferenceSession(weights("detection"),providers=["CPUExecutionProvider"])
        self.arc = convert(onnx.load(weights("recognition"))).eval().to(self.device).requires_grad_(False)
        # Pin the CLIP revision and download only the configuration and image weights.
        clip_source = dict(repo_id="openai/clip-vit-base-patch32", cache_dir=CACHE, revision="c237dc49a33fc61debc9276459120b7eac67e7ef")
        hf_hub_download(filename="config.json", **clip_source)
        clip_weights = hf_hub_download(filename="model.safetensors", **clip_source)
        self.clip = CLIPVisionModelWithProjection.from_pretrained(os.path.dirname(clip_weights),use_safetensors=True).eval().to(self.device).requires_grad_(False)

    def boxes(self,img):
        """Detect faces in a resized image and convert ONNX anchor predictions to original coordinates."""
        h,w = img.shape[:2]
        scale = 640/max(h,w)
        # Letterbox the image into a fixed 640-pixel detector input.
        frame = np.zeros((640,640,3),np.uint8)
        small = cv2.resize(img,(max(1,round(w*scale)),max(1,round(h*scale))))
        frame[:small.shape[0],:small.shape[1]] = small
        blob = cv2.dnn.blobFromImage(frame,1/128,(640,640),(127.5,)*3)
        out = self.detector.run(None,{self.detector.get_inputs()[0].name:blob})
        rects,scores = [],[]
        # Decode confidence and bounding-box outputs for each detector stride.
        for i,stride in enumerate((8,16,32)):
            side = 640//stride
            centers = np.indices((side,side))[::-1].transpose(1,2,0).reshape(-1,2).repeat(2,axis=0)*stride
            conf = out[i].reshape(-1)
            for idx in np.flatnonzero(conf>=.9):
                x,y = centers[idx]
                l,t,r,b = out[i+3].reshape(-1,4)[idx]*stride
                x1,y1 = max(0,int((x-l)/scale)),max(0,int((y-t)/scale))
                x2,y2 = min(w,int((x+r)/scale)),min(h,int((y+b)/scale))
                if min(x2-x1,y2-y1)>=40:
                    rects.append((x1,y1,x2-x1,y2-y1))
                    scores.append(float(conf[idx]))
        indices = np.asarray(cv2.dnn.NMSBoxes(rects,scores,.89,.4)).flatten()
        return sorted([rects[j] for j in indices],key=lambda b:b[2]*b[3],reverse=True)[:10]

    def shield(self,img,strength):
        """Optimize a low-visibility perturbation that reduces semantic and face-feature consistency."""
        eps,step,steps,bg,weight = PRESETS[strength]
        h,w = img.shape[:2]
        # Bound processing resolution while retaining the original dimensions for final output.
        ratio = min(1,1024/max(h,w))
        work = cv2.resize(img,(max(1,round(w*ratio)),max(1,round(h*ratio))))
        boxes = self.boxes(work)
        # Build a spatial mask that applies stronger protection around detected faces.
        mask = np.full(work.shape[:2],bg,np.float32)
        yy,xx = np.ogrid[:mask.shape[0],:mask.shape[1]]
        for x,y,bw,bh in boxes:
            dist = np.maximum(np.maximum(x-xx,xx-x-bw)/bw,np.maximum(y-yy,yy-y-bh)/bh)
            mask = np.maximum(mask,bg+(1-bg)*np.clip(1-dist/.2,0,1))
        mask = torch.as_tensor(mask,dtype=torch.float32,device=self.device)
        base = torch.as_tensor(work,device=self.device).permute(2,0,1)[None].float()/255
        def resize(t,size):
            """Resize a tensor batch for the fixed input size required by a model."""
            return F.interpolate(t,size=(size,size),mode="bilinear",align_corners=False,antialias=True)
        def semantic(t):
            """Normalize pixels and extract a global CLIP image embedding."""
            mean=t.new_tensor([.48145466,.4578275,.40821073])[None,:,None,None]
            std=t.new_tensor([.26862954,.26130258,.27577711])[None,:,None,None]
            return self.clip(pixel_values=(resize(t,224)-mean)/std).image_embeds
        with torch.no_grad():
            target = semantic(base)
        limit = mask*(eps/255)
        delta = (torch.rand_like(base)*2-1)*limit
        for _ in range(steps):
            # Compute the semantic loss and how it changes the current image perturbation.
            delta.requires_grad_()
            candidate = (base+delta).clamp(0,1)
            loss = F.cosine_similarity(semantic(candidate),target).mean()
            if boxes:
                loss = loss*(1-weight)
            grad, = torch.autograd.grad(loss,delta)
            for x,y,bw,bh in boxes:
                # Slightly vary each face crop and add a face-recognition similarity penalty.
                x=int(np.clip(x+round(np.random.uniform(-.05,.05)*bw),0,work.shape[1]-bw))
                y=int(np.clip(y+round(np.random.uniform(-.05,.05)*bh),0,work.shape[0]-bh))
                def face(t):
                    return self.arc(resize(t[:,:,y:y+bh,x:x+bw],112)*2-1).flatten(1)
                with torch.no_grad():
                    ref=face(base)
                sim=F.cosine_similarity(face((base+delta).clamp(0,1)),ref).mean()
                grad += torch.autograd.grad(sim,delta)[0]*(weight/len(boxes))
            # Apply an bounded signed-gradient update and keep perturbation within its mask limit.
            delta=(delta.detach()-grad.sign()*(step/255)*mask).clamp(-limit,limit)
        # Upscale the processing-sized noise, blend it into the original, and quantize the result.
        noise = delta[0].permute(1,2,0).cpu().numpy()*255
        return np.rint(np.clip(img+cv2.resize(noise,(w,h)),0,255)).astype(np.uint8),len(boxes)
