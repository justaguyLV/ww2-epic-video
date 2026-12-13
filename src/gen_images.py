"""Generate scene images with SDXL-Turbo on CPU.  python src/gen_images.py --shard 0 --of 4"""
import json, os, sys, time, argparse, torch
from diffusers import AutoPipelineForText2Image
ap = argparse.ArgumentParser(); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--of", type=int, default=1)
a = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STYLE = "epic cinematic oil painting, dramatic lighting, muted earthy colors, highly detailed, concept art, "
scenes = json.load(open(os.path.join(ROOT, "data", "scenes.json"), encoding="utf-8"))
jobs = [(si, k, p) for si, sc in enumerate(scenes) for k, p in enumerate(sc["prompts"])]
mine = [j for n, j in enumerate(jobs) if n % a.of == a.shard]
os.makedirs(os.path.join(ROOT, "images"), exist_ok=True)
pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sdxl-turbo", torch_dtype=torch.float32)
for si, k, p in mine:
    out = os.path.join(ROOT, "images", f"{si:02d}_{k}.jpg")
    if os.path.exists(out): continue
    t = time.time()
    im = pipe(prompt=STYLE + p, num_inference_steps=4, guidance_scale=0.0, width=1024, height=576,
              generator=torch.Generator().manual_seed(1000 + si * 10 + k)).images[0]
    im.save(out, quality=94); print(out, int(time.time() - t), "s", flush=True)
