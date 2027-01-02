## Highlights

- Mistral 5 Nano goes on with a long chat instead of reading it again, starts at 256K on 8 GB, and is set up with a better file and a 64K context
- Mistral 5 Nano writes about twice as fast on an RTX 30, and its bigger files faster where they don't fit in the GPU and the RAM
- Mistral 5 Nano's faster path is on with an RTX 20 or 40 too: it isn't measured there, so the first start checks it and goes back by itself if it fails
- Gemma 4 and GLM-4.7-Flash read a prompt sooner and write faster, and GLM downloads its drafter with the model
- Models on llama.cpp draft too: Qwen3.5-9B writes almost three times as fast on an RTX 5070 Laptop with a DFlash 2 drafter
- Long chats with Qwen4 and Mistral 5 Nano are saved on the SSD: after a restart they go on without being read again
- Inkling 2 Mini and Qwen3.8-Flash-Next read pictures
- Qwen4 no longer slips Chinese characters into answers in other languages
- Point Mantissa at a folder of your own GGUFs: it lists every model, and says why one can't run
- A benchmark in the app: the tokens your PC writes and reads in a second, saved as an image or as text
- A clearer setup: what is missing, from the NVIDIA driver to half a download, and what to do
- The reasoning as a trace you can scroll back while the model thinks, and the thinking levels each model really has
- In the chat: reply to a part of an answer, send a question while another chat answers, drag chats into folders
- `Mantissa-Server-Windows.zip`: the engines and the server without the app's window, for a terminal or Open WebUI

New in 2.2.1: a Models page with 109 quants by level, and Mistral 5 Nano in ISTA-DASLab's GSQ-RCO IQ2_XXS.
