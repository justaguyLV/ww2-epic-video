import time, torch
from diffusers import AutoPipelineForText2Image
t0=time.time()
pipe=AutoPipelineForText2Image.from_pretrained("stabilityai/sdxl-turbo",torch_dtype=torch.float32)
print("load",int(time.time()-t0),"s",flush=True)
p="epic cinematic oil painting, Allied soldiers storming Omaha Beach at dawn, D-Day 1944, smoke, explosions, dramatic backlight, highly detailed, concept art, muted colors"
for i,(w,h,st) in enumerate([(768,432,4),(1024,576,4)]):
    t=time.time()
    im=pipe(prompt=p,num_inference_steps=st,guidance_scale=0.0,width=w,height=h).images[0]
    im.save(f"probe/cpu_{w}.jpg",quality=92); print(w,h,st,"steps",int(time.time()-t),"s",flush=True)
