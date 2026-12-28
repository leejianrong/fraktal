# Hosted demo: images and k3s manifests

One pod, two containers. `web` (nginx) serves the Godot web export and relays `/ws` to `sim`, which
runs `fraktal sim-host` with the recorded scenario `scenarios/heroes_recorded.yaml`: every visitor gets
their own simulation process (a cap of 10, quiet sessions dropped after 30 s, 15 minutes at most) and the
walkers' model decisions are played back from a recording, so nothing calls a model.

```bash
deploy/build.sh export     # deploy/site: the Godot web export with the demo tile packed in (needs the
                           # Godot Web export templates: godot/README.md section 3c)
deploy/build.sh images     # fraktal-sim:dev and fraktal-web:dev, with podman (or CONTAINER_ENGINE=docker)
```

Tag and push the images to a registry the cluster can pull from (or import them into k3s's
containerd), edit the image names, host and TLS issuer in `deploy/k8s/fraktal-demo.yaml`, then apply it.
This repo applies nothing and pushes nothing. There is no auth: anyone who can reach the host can start
sessions up to the cap, and the cap is the only abuse control, so put it behind whatever access
control you want.

Try the two images without a cluster (a podman pod shares localhost like a k8s pod does):

```bash
podman pod create --name fraktal-try -p 127.0.0.1:8085:8080
podman run -d --pod fraktal-try localhost/fraktal-sim:dev
podman run -d --pod fraktal-try localhost/fraktal-web:dev
# open http://127.0.0.1:8085/ ; stop with: podman pod rm -f fraktal-try
```

Checked on 2026-12-29 this way: three visitors through nginx's `/ws` each got 10.3 frames a second, and
Firefox on `index.html` (no query string: the viewer connects to `/ws` of the host it was served from)
drew 10 cars and 13 people at 60 fps with commands acknowledged. Not checked: a real k3s cluster, TLS,
the Ingress and sizing there. Measured per session: about 280 MB and 16 % of a core; the manifest
requests 2 CPUs and 3 GiB for the ten sessions of the cap.

The demo world is generated in the image from a fixed seed, and the tile in the web export from the same
seed, so what visitors see is what is simulated. Both go stale together: rebuild both when the
generator or the scenario changes.
