import time, torch
from diffusers import AutoPipelineForText2Image
pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sdxl-turbo", torch_dtype=torch.float32)
scene = "Allied soldiers storming a beach at dawn, D-Day 1944, smoke and explosions, ships on the horizon"
styles = {
 "1_oil_painting": "epic cinematic oil painting, dramatic backlight, muted earthy colors, highly detailed concept art, " ,
 "2_comic": "bold graphic novel comic book art, thick ink outlines, halftone shading, dynamic composition, limited color palette, ",
 "3_film_still": "photorealistic cinematic film still, 35mm, anamorphic lens, film grain, teal and orange color grade, shallow depth of field, ",
 "4_propaganda_poster": "vintage 1940s propaganda poster illustration, flat bold shapes, screen print texture, red and cream palette, heroic composition, ",
}
for name, st in styles.items():
    t = time.time()
    im = pipe(prompt=st + scene, num_inference_steps=4, guidance_scale=0.0, width=1024, height=576,
              generator=torch.Generator().manual_seed(11)).images[0]
    im.save(f"samples/{name}.jpg", quality=93)
    print(name, int(time.time() - t), "s", flush=True)
