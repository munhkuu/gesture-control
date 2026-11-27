# Publishing gesture-control

Checked 2026-11-27: `munhkuu/gesture-control` is free (`gh repo view` says it doesn't exist).

**Before you push:** record the demo GIF (the README already points at `docs/demo.gif`):

1. `gesture-control run --small-preview` and drag the small camera window to a corner.
2. Press Ctrl+Shift+Alt+R (GNOME's screen recorder), do ~15 s of gestures: move the cursor,
   click something, scroll a page, open palm on a video. Press Ctrl+Shift+Alt+R again.
3. `tools/make_demo_gif.sh ~/Videos/Screencasts/<file>.webm 0 12` writes `docs/demo.gif`.
4. `git add docs/demo.gif && git commit -m "README: add demo GIF"`

**Description** (under 350 characters):

> Control a Linux laptop with webcam hand gestures: move the mouse, click, scroll, switch apps, pause videos. CPU only, offline, works on Wayland via uinput. Rules work out of the box; train a kNN on your own hands. Includes a C++ live program (ONNX Runtime, 49 MB RAM).

**Topics:** gesture-recognition, hand-tracking, mediapipe, computer-vision, linux, wayland, accessibility, opencv, onnxruntime, uinput

```bash
cd ~/Projects/gesture-control
gh repo create munhkuu/gesture-control --public --source . --remote origin --description "Control a Linux laptop with webcam hand gestures: move the mouse, click, scroll, switch apps, pause videos. CPU only, offline, works on Wayland via uinput. Rules work out of the box; train a kNN on your own hands. Includes a C++ live program (ONNX Runtime, 49 MB RAM)." --push
gh repo edit munhkuu/gesture-control --add-topic gesture-recognition,hand-tracking,mediapipe,computer-vision,linux,wayland,accessibility,opencv,onnxruntime,uinput
git tag -a v0.1.0 -m "v0.1.0" && git push origin v0.1.0
gh release create v0.1.0 --title "v0.1.0" --notes-file CHANGELOG.md
```
