import requests, time, base64, sys, json
API="https://aihorde.net/api/v2"
H={"apikey":"0000000000","Client-Agent":"ww2-epic-video:1:justaguyLV"}
body={"prompt":"epic cinematic oil painting, Allied soldiers storming Omaha Beach at dawn, D-Day 1944, smoke, explosions, dramatic backlight, highly detailed, concept art, muted colors, film still ### text, watermark, blurry, modern",
      "params":{"width":1024,"height":576,"steps":28,"cfg_scale":6.5,"sampler_name":"k_euler_a","n":1},
      "nsfw":False,"censor_nsfw":True,"models":["SDXL 1.0"],"r2":True,"shared":False}
t0=time.time()
r=requests.post(f"{API}/generate/async",json=body,headers=H,timeout=60); print("submit",r.status_code,r.text[:300]); r.raise_for_status()
rid=r.json()["id"]
while time.time()-t0<900:
    c=requests.get(f"{API}/generate/check/{rid}",timeout=30).json()
    print(int(time.time()-t0),"s",{k:c.get(k) for k in("queue_position","wait_time","processing","finished","faulted")},flush=True)
    if c.get("done") or c.get("faulted"): break
    time.sleep(10)
s=requests.get(f"{API}/generate/status/{rid}",timeout=60).json()
g=(s.get("generations") or [{}])[0]
print("model",g.get("model"),"worker",g.get("worker_name"),"total",int(time.time()-t0),"s")
img=g.get("img")
if img:
    if img.startswith("http"): data=requests.get(img,timeout=60).content
    else: data=base64.b64decode(img)
    open("probe/horde.webp","wb").write(data); print("saved",len(data))
