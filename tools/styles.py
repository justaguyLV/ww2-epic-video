import sys, time, torch
from diffusers import AutoPipelineForText2Image
STYLES = {
 "oil":    "epic cinematic dark oil painting, muted earthy colors, dramatic backlight, painterly brush strokes, concept art",
 "comic":  "graphic novel comic book illustration, bold black ink lines, halftone shading, dramatic saturated colors, dynamic composition",
 "film":   "photorealistic cinematic film still, 35mm lens, shallow depth of field, heavy film grain, desaturated teal and orange grade",
 "poster": "vintage 1940s propaganda poster illustration, bold flat colors, limited palette, screen print texture, heroic composition",
}
name = sys.argv[1]
scene = "Allied soldiers storming Omaha Beach at dawn, D-Day 1944, smoke and explosions, wide shot"
pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sdxl-turbo", torch_dtype=torch.float32)
t = time.time()
im = pipe(prompt=f"{scene}, {STYLES[name]}", num_inference_steps=4, guidance_scale=0.0, width=1024, height=576).images[0]
im.save(f"probe/style_{name}.jpg", quality=92); print(name, int(time.time()-t), "s")
