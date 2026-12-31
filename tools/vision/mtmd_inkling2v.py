"""tools/vision/mtmd_inkling2v.py - Inkling 2's image tower in llama.cpp's mtmd, at the commit setup pins.

The pinned llama.cpp is older than the tower (upstream since b12590: tools/mtmd/models/inkling2v.cpp, MIT, the ggml
authors) and names its classes otherwise, so mantissa-vision gets it from here: the graph, the preprocessor and the cases
of the projector "inkling2v", as upstream has them.  A llama.cpp that knows it already is left as it is.  Called by
mtmd_patch.py; the text model's GGUF, which the pinned commit can't open, is tools/vision_vocab.py's matter.
"""
from __future__ import annotations

import pathlib

GRAPH = """#include "models.h"

// (Mantissa, tools/vision/mtmd_inkling2v.py: llama.cpp b12590's models/inkling2v.cpp)
// ViT with a CLS token, learned position embeddings and 2D RoPE; the patches are merged before the projector
ggml_cgraph * clip_graph_inkling2v::build() {
    const int n_pos = n_patches + 1;
    auto * pos_w = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pos);
    ggml_set_name(pos_w, "pos_w");
    ggml_set_input(pos_w);
    auto * pos_h = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pos);
    ggml_set_name(pos_h, "pos_h");
    ggml_set_input(pos_h);

    auto * cur = build_inp();
    cb(cur, "patch_embd", -1);
    cur = ggml_add(ctx0, cur, resize_position_embeddings(GGML_SCALE_MODE_BILINEAR));
    auto * cls = ggml_add(ctx0, model.class_embedding, model.class_position_embedding);
    cur = ggml_concat(ctx0, cls, cur, 1);
    cb(cur, "embeddings", -1);

    auto add_pos = [&](ggml_tensor * x, const clip_layer &) {
        return build_rope_2d(ctx0, x, pos_w, pos_h, hparams.rope_theta, false);
    };
    cur = build_vit(cur, n_pos, NORM_TYPE_NORMAL, hparams.ffn_op, nullptr, add_pos);
    cb(cur, "encoder_out", -1);

    // remove CLS token
    cur = ggml_view_2d(ctx0, cur, n_embd, n_patches, cur->nb[1], cur->nb[1]);
    cur = build_patch_merge_permute(cur, hparams.n_merge);
    cur = build_ffn(cur, model.mm_1_w, model.mm_1_b, nullptr, nullptr, model.mm_2_w, model.mm_2_b, FFN_GELU_ERF, -1);
    cb(cur, "projected", -1);
    ggml_build_forward_expand(gf, cur);
    return gf;
}
"""

PREPROCESS = """//
// mtmd_image_preprocessor_inkling2v
//

mtmd_image_preproc_out mtmd_image_preprocessor_inkling2v::preprocess(const clip_image_u8 & input) const {
    const int align = hparams.patch_size * hparams.n_merge;
    auto size = input.get_size();
    clip_image_u8 resized;
    const bool too_large = hparams.image_max_pixels > 0 &&
        int64_t(CLIP_ALIGN(size.width, align)) * CLIP_ALIGN(size.height, align) > hparams.image_max_pixels;
    if (too_large) {
        // the reference does not resize; this only bounds the number of image tokens
        img_tool::calc_size_opt opts;
        opts.align_size = align;
        opts.max_pixels = hparams.image_max_pixels;
        size = img_tool::calc_size_preserved_ratio(size, opts);
        img_tool::resize(input, resized, size, hparams.image_resize_algo, PAD_NONE);
    }
    const clip_image_u8 & img = too_large ? resized : input;
    const int width  = CLIP_ALIGN(size.width,  align);
    const int height = CLIP_ALIGN(size.height, align);
    clip_image_f32 padded;
    padded.set_size({width, height}, img.is_placeholder(), false);
    if (!img.is_placeholder()) {
        std::vector<float> pixels(size_t(width) * height * 3, -1.0f);
        const auto & src = img.get_ro_buf();
        for (int y = 0; y < size.height; ++y) {
            std::copy_n(src.begin() + size_t(y) * size.width * 3, size_t(size.width) * 3, pixels.begin() + size_t(y) * width * 3);
        }
        padded.cpy_buf(pixels);
        // Match the reference's fused rescale and normalization, including negative padding.
        float mean[3], std[3];
        for (int c = 0; c < 3; ++c) {
            mean[c] = hparams.image_mean[c] * 255.0f;
            std[c] = hparams.image_std[c] * 255.0f;
        }
        padded.normalize(mean, std);
    }
    mtmd_image_preproc_out result;
    result.append(hparams, padded, false);
    return result;
}

"""


def patch(root: pathlib.Path, edit) -> bool:
    """The tower added to the llama.cpp at `root` with mtmd_patch.py's `edit`; False: it has it already (upstream's)."""
    mtmd = root / "tools" / "mtmd"
    if (mtmd / "mtmd-impl.h").exists() and "inkling2v" in (mtmd / "mtmd-impl.h").read_text(encoding="utf-8"):
        return False
    edit(mtmd / "clip-impl.h", [
        ("    PROJECTOR_TYPE_MUSE_GLIMMER,\n    PROJECTOR_TYPE_UNKNOWN,\n",
         "    PROJECTOR_TYPE_MUSE_GLIMMER,\n    PROJECTOR_TYPE_INKLING2V,\n    PROJECTOR_TYPE_UNKNOWN,\n"),
        ('    { PROJECTOR_TYPE_MUSE_GLIMMER,      "muse-glimmer"},\n',
         '    { PROJECTOR_TYPE_MUSE_GLIMMER,      "muse-glimmer"},\n'
         '    { PROJECTOR_TYPE_INKLING2V,         "inkling2v"},\n'),
        ('#define TN_CLASS_EMBD      "v.class_embd"\n',
         '#define TN_CLASS_EMBD      "v.class_embd"\n#define TN_CLASS_POS_EMBD  "v.class_position_embd.weight"\n')])
    edit(mtmd / "clip-model.h", [
        ("    ggml_tensor * class_embedding = nullptr;\n",
         "    ggml_tensor * class_embedding = nullptr;\n"
         "    ggml_tensor * class_position_embedding = nullptr;   // (inkling2v)\n")])
    edit(mtmd / "models" / "models.h", [
        ("struct clip_graph_muse_glimmer : clip_graph {\n",
         "struct clip_graph_inkling2v : clip_graph {\n"
         "    clip_graph_inkling2v(clip_ctx * ctx, const clip_image_f32 & img) : clip_graph(ctx, img) {}\n"
         "    ggml_cgraph * build() override;\n"
         "};\n\n"
         "struct clip_graph_muse_glimmer : clip_graph {\n")])
    (mtmd / "models" / "inkling2v.cpp").write_text(GRAPH, encoding="utf-8", newline="\n")
    edit(mtmd / "CMakeLists.txt", [
        ("            models/muse-glimmer.cpp\n",
         "            models/muse-glimmer.cpp\n            models/inkling2v.cpp\n")])
    edit(mtmd / "clip.cpp", [
        ("                builder = std::make_unique<clip_graph_muse_glimmer>(ctx, img);\n            } break;\n",
         "                builder = std::make_unique<clip_graph_muse_glimmer>(ctx, img);\n            } break;\n"
         "        case PROJECTOR_TYPE_INKLING2V:\n            {\n"
         "                builder = std::make_unique<clip_graph_inkling2v>(ctx, img);\n            } break;\n"),
        ("                case PROJECTOR_TYPE_MUSE_GLIMMER:\n                    {\n"
         "                        hparams.n_merge = 2; // pixel-shuffle downsample after the ViT\n",
         "                case PROJECTOR_TYPE_INKLING2V:\n                    {\n"
         "                        hparams.ffn_op = FFN_GELU_ERF;\n"
         "                        log_ffn_op = \"gelu_erf\";\n"
         "                        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge);\n"
         "                        GGML_ASSERT(hparams.n_merge > 0);\n"
         "                        hparams.rope_theta = 10000.0f;\n"
         "                        hparams.set_limit_image_tokens(1, 4096);\n"
         "                        hparams.set_warmup_n_tokens(32*32); // avoid OOM on warmup\n"
         "                    } break;\n"
         "                case PROJECTOR_TYPE_MUSE_GLIMMER:\n                    {\n"
         "                        hparams.n_merge = 2; // pixel-shuffle downsample after the ViT\n"),
        ("            case PROJECTOR_TYPE_MUSE_GLIMMER:\n                {\n"
         "                    // 3-linear MLP: fc -> erf-GELU -> proj -> erf-GELU -> vision_proj (into LLM residual dim)\n",
         "            case PROJECTOR_TYPE_INKLING2V:\n                {\n"
         "                    // these come from the generic path above, where they are optional\n"
         "                    if (!model.class_embedding || !model.position_embeddings || !model.pre_ln_w || !model.pre_ln_b) {\n"
         "                        throw std::runtime_error(string_format(\"%s: missing class_embd, position_embd or pre_ln\\n\", __func__));\n"
         "                    }\n"
         "                    model.class_position_embedding = get_tensor(TN_CLASS_POS_EMBD);\n"
         "                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 1, \"weight\"));\n"
         "                    model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 1, \"bias\"), false);\n"
         "                    model.mm_2_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, \"weight\"));\n"
         "                    model.mm_2_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, \"bias\"), false);\n"
         "                } break;\n"
         "            case PROJECTOR_TYPE_MUSE_GLIMMER:\n                {\n"
         "                    // 3-linear MLP: fc -> erf-GELU -> proj -> erf-GELU -> vision_proj (into LLM residual dim)\n"),
        ("        case PROJECTOR_TYPE_STEP3VL:\n            return img->nx() / (params.patch_size * params.n_merge);\n",
         "        case PROJECTOR_TYPE_STEP3VL:\n        case PROJECTOR_TYPE_INKLING2V:\n"
         "            return img->nx() / (params.patch_size * params.n_merge);\n"),
        ("        case PROJECTOR_TYPE_STEP3VL:\n            return img->ny() / (params.patch_size * params.n_merge);\n",
         "        case PROJECTOR_TYPE_STEP3VL:\n        case PROJECTOR_TYPE_INKLING2V:\n"
         "            return img->ny() / (params.patch_size * params.n_merge);\n"),
        ("        case PROJECTOR_TYPE_STEP3VL:\n            {\n"
         "                int x_patch = img->nx() / (params.patch_size * params.n_merge);\n",
         "        case PROJECTOR_TYPE_STEP3VL:\n        case PROJECTOR_TYPE_INKLING2V:\n            {\n"
         "                int x_patch = img->nx() / (params.patch_size * params.n_merge);\n"),
        ("        case PROJECTOR_TYPE_MUSE_GLIMMER:\n            {\n"
         "                const int grid_w = pos_w;            // image_size_width  / patch_size\n",
         "        case PROJECTOR_TYPE_INKLING2V:\n            {\n"
         "                // CLS is at position 0, the patches are 1-indexed\n"
         "                std::vector<int32_t> positions_w{0}, positions_h{0};\n"
         "                for (int y = 0; y < pos_h; ++y) {\n"
         "                    for (int x = 0; x < pos_w; ++x) {\n"
         "                        positions_w.push_back(x + 1);\n"
         "                        positions_h.push_back(y + 1);\n"
         "                    }\n"
         "                }\n"
         "                set_input_i32(\"pos_w\", positions_w);\n"
         "                set_input_i32(\"pos_h\", positions_h);\n"
         "            } break;\n"
         "        case PROJECTOR_TYPE_MUSE_GLIMMER:\n            {\n"
         "                const int grid_w = pos_w;            // image_size_width  / patch_size\n"),
        ("        case PROJECTOR_TYPE_MUSE_GLIMMER:\n            return ctx->model.mm_2_w->ne[1];\n",
         "        case PROJECTOR_TYPE_MUSE_GLIMMER:\n        case PROJECTOR_TYPE_INKLING2V:\n"
         "            return ctx->model.mm_2_w->ne[1];\n")])
    edit(mtmd / "mtmd-image.h", [
        ("// pick the patch grid closest to the input aspect ratio under the per-image token cap, stretch-resize.\n",
         "// pad bottom-right to a multiple of patch_size*n_merge; resize only if the image is above image_max_pixels\n"
         "struct mtmd_image_preprocessor_inkling2v : mtmd_image_preprocessor {\n"
         "    mtmd_image_preprocessor_inkling2v(const clip_ctx * ctx) : mtmd_image_preprocessor(ctx) {}\n"
         "    mtmd_image_preproc_out preprocess(const clip_image_u8 & img) const override;\n"
         "};\n\n"
         "// pick the patch grid closest to the input aspect ratio under the per-image token cap, stretch-resize.\n")])
    edit(mtmd / "mtmd-image.cpp", [
        ("//\n// mtmd_image_preprocessor_muse_glimmer\n//\n",
         PREPROCESS + "//\n// mtmd_image_preprocessor_muse_glimmer\n//\n")])
    edit(mtmd / "mtmd.cpp", [
        ("            case PROJECTOR_TYPE_MUSE_GLIMMER:\n                {\n"
         "                    img_beg = \"<|image_start|>\";\n",
         "            case PROJECTOR_TYPE_INKLING2V:\n                {\n"
         "                    // the chat template code gives the image its own message block\n"
         "                    img_beg = \"<|content_image|>\";\n"
         "                    image_preproc = std::make_unique<mtmd_image_preprocessor_inkling2v>(ctx_v);\n"
         "                } break;\n"
         "            case PROJECTOR_TYPE_MUSE_GLIMMER:\n                {\n"
         "                    img_beg = \"<|image_start|>\";\n")])
    return True
