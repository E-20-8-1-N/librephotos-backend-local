---
title: "📝 Image Captioning"
description: "What is image captioning and how do I use it?"
sidebar_position: 9
---

## What is image captioning?

The goal of automatic image captioning is to understand the content of an image and then produce a coherent and contextually relevant sentence or phrase that describes what is happening in the image.

To use the feature, open one of your own photos and click the information icon in the top bar to show the details panel. In the **Caption** section, click the pencil icon in the top-right corner of the caption box to start editing, then click the wand icon that appears in its place. Once a caption has been generated, it appears as a suggestion just above the caption box — click it to drop the text into the caption field, then press the green tick below the box to save it. (If a caption has already been generated for this photo, the suggestion appears as soon as you start editing.) The wand, cancel and tick controls are only shown while you are editing, and captions cannot be generated on publicly shared photos.

## dev-upstream fork behavior (not released upstream)

This fork calls the `inference` container directly for both automatic scan
generation and the manual caption action. LibrePhotos manages the background
queue, retries and cancellation; Generated captions and Things are saved
in LibrePhotos only, with no changes to media files or XMP sidecars. Saving a
caption in the lightbox also updates only the database.

To write a caption into file metadata, explicitly call
`PATCH /api/photos/<photo_id>/metadata/` with `{"caption": "caption"}`. It follows
the photo owner's metadata write preference. In **Media File** mode, this writes
`EXIF:ImageDescription` for photos or `Keys:Description` for videos; **Sidecar
File** writes XMP, and **Off** keeps the caption in LibrePhotos only. See the
[integration reference](../installation/environment-variables.md#dev-upstream-integration-not-released-upstream)
for configuration and retry behavior.

## Which model writes the captions?

In this fork, the inference server's `VLM_MODEL_NAME` controls the
model, defaulting to `Qwen3.5-9B-GGUF`. The legacy **Captioning Model** selection,
including `None`, and the caption-context controls below do not affect this
integration. To disable an output, use its feature switch in the Admin Area or
the `FEATURE_IMAGE_CAPTIONING` / `FEATURE_SCENE_CLASSIFICATION` environment
variables. The following model and context description applies to upstream's
built-in captioner, not this fork's direct-inference path.

Captions come from [LFM2.5-VL](https://huggingface.co/LiquidAI/LFM2.5-VL-450M), a small vision-language model from Liquid AI that runs on ONNX Runtime like every other model in LibrePhotos. There is nothing to pick: the files (about 370 MB) are fetched with the other models while captioning is on. _Not released yet:_ with captioning turned off they are not downloaded; turning it on again downloads them when you save the site settings or ask for a caption. The model needs about 0.9 GB of RAM while it captions and takes a few seconds per photo on an older desktop CPU, under a second on a recent one.

It writes one natural sentence, for example "A rocket is taking off from a launch pad at night, with two tall metal towers flanking the launch site." Because it is a vision-language model it also takes instructions, which is what the caption context settings below use.

To turn automatic captioning off, set `Captioning Model` to `None` in the `Admin Area`; an administrator can also switch the feature off for the whole deployment with the `FEATURE_IMAGE_CAPTIONING` environment variable. The earlier captioning models (im2txt, BLIP, Florence-2 and Moondream) and the separate Mistral language model were retired; an install that had any of them selected is moved to LFM2.5-VL automatically.

## Caption context: names and places

A caption is better when it can say who is in the photo and where it was taken. LibrePhotos already knows both, from face recognition and reverse geocoding, and passes them to the captioning model in its prompt. Each user controls this in their own `Settings`, under **Caption Context**:

- **Tell the captioning model what LibrePhotos knows about a photo** turns the context on. Default `On`.
- **Use the names of recognised people in captions** adds the recognised, named person to the prompt. The model is asked to use the name directly, as a friend tagging a photo would ("Grace in a simple gray shirt, standing against a blue background"). Only has an effect when the photo has a recognised, named person. Default `On`.
- **Mention where the photo was taken in captions** adds the photo's geocoded location. Only has an effect when the photo has one. Default `On`.

With the context switched off, the model is simply asked to describe the photo.
