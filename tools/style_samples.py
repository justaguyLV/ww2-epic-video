import time, torch
from diffusers import AutoPipelineForText2Image
pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sdxl-turbo", torch_dtype=torch.float32)
scene = "Allied soldiers storming Omaha Beach at dawn, D-Day 1944, smoke and explosions, dramatic backlight"
styles = {
 "oil":    "epic cinematic oil painting, dramatic chiaroscuro, muted earthy colors, highly detailed concept art",
 "comic":  "graphic novel illustration, bold black ink lines, halftone shading, dramatic saturated colors, comic book art",
 "film":   "photorealistic cinematic film still, 35mm anamorphic lens, shallow depth of field, heavy film grain, teal and orange color grade, war movie",
 "poster": "vintage 1940s propaganda poster, bold flat colors, strong geometric composition, lithograph print texture",
}
for k, s in styles.items():
    t = time.time()
    im = pipe(prompt=f"{scene}, {s}", num_inference_steps=4, guidance_scale=0.0, width=1024, height=576).images[0]
    im.save(f"probe/styles/{k}.jpg", quality=92); print(k, int(time.time()-t), "s", flush=True)
