import sys, time, torch
from diffusers import AutoPipelineForText2Image
STYLES = {
 "oil":    "epic cinematic oil painting, dark moody atmosphere, muted earthy colors, dramatic backlight, rich brush strokes, concept art",
 "comic":  "graphic novel comic book illustration, bold black ink outlines, halftone dots, dramatic saturated colors, dynamic composition",
 "film":   "photorealistic cinematic film still, 35mm anamorphic lens, heavy film grain, desaturated teal and orange grade, shot on Arri Alexa",
 "poster": "vintage 1940s war propaganda poster, bold flat colors, lithograph print texture, art deco stylization, strong diagonal composition",
}
s = sys.argv[1]
scene = "Allied soldiers storming a beach at dawn, D-Day Normandy 1944, explosions, smoke, landing craft"
pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sdxl-turbo", torch_dtype=torch.float32)
t = time.time()
im = pipe(prompt=f"{scene}, {STYLES[s]}", num_inference_steps=4, guidance_scale=0.0, width=1024, height=576,
          generator=torch.Generator().manual_seed(11)).images[0]
im.save(f"styles/style_{s}.jpg", quality=92)
print(s, "done", int(time.time() - t), "s")
