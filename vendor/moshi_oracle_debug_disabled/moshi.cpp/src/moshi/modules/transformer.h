#pragma once

#include "gating.h"
#include "rope.h"
#include <cstdlib>
#ifndef BMO_DEBUG_VERBOSE_DECLARED
#define BMO_DEBUG_VERBOSE_DECLARED
static const bool g_debug_verbose = (std::getenv("BMO_DEBUG_VERBOSE") != nullptr);
#endif

// BMO_DUMP_LAYERS instrumentation (kernel sign-off, single-forward-pass residual
// diff, OLD vs NEW BMO_TIER GEMV kernel). Pure read/dump, behaviorally inert —
// does not alter any computed value. Same precedent as the TOKEN_GEN printf
// added in commit 2655313. Gated at runtime behind the BMO_DUMP_LAYERS env var
// (checked in lm.h, moshi_lmgen_step) so it is a no-op unless explicitly enabled.
//
// g_bmo_dump_collecting is bracketed (set true/false) around the ONE-TIME graph
// build of lm->transformer (the 32-layer main temporal transformer) in
// moshi_lmmodel_forward_text_build (lm.h), so only that transformer's per-layer
// gating-FFN output tensors are captured here, in call order (== layer index),
// not the depformer's or mimi's (which take different, non-graph-build code
// paths and never see g_bmo_dump_collecting == true).
static bool g_bmo_dump_collecting = false;
static std::vector<ggml_tensor *> g_bmo_dump_layer_tensors;

/*****************************************\
 * moshi.modules.transformer.RMSNorm
\*****************************************/

struct moshi_rms_norm_t {
    float eps;
    ggml_tensor * alpha;
};

ggml_tensor * moshi_rms_norm(
        ggml_context * ctx,
        moshi_rms_norm_t * norm,
        ggml_tensor * x ) {
    if ( x->type != GGML_TYPE_F32 )
        x = ggml_cast( ctx, x, GGML_TYPE_F32 );
    auto y = ggml_rms_norm( ctx, x, norm->eps );
    return ggml_mul( ctx, norm->alpha, y );
}

void get_weights( WeightLoader * loader, std::string path, moshi_rms_norm_t * norm ) {
    auto n = loader->fetch( &norm->alpha, path + "alpha", (void*)ggml_rms_norm );
    assert( n );
}

/*****************************************\
 * moshi.modules.transformer.LayerScale
\*****************************************/

struct moshi_layer_scale_t {
    ggml_tensor * scale;
};

ggml_tensor * moshi_layer_scale(
        ggml_context * ctx,
        moshi_layer_scale_t * m,
        ggml_tensor * x ) {
    return ggml_mul( ctx, x, m->scale );
}

void get_weights( WeightLoader * loader, std::string path,
        moshi_layer_scale_t * scale ) {
    auto n = loader->fetch( &scale->scale, path + "scale", (void*)ggml_mul );
    assert( n );
}

/*****************************************\
 * moshi.modules.transformer.LayerScale
\*****************************************/

ggml_tensor * moshi_apply_weights_per_step_linear(
        ggml_context * ctx,
        own_ptr_vector<torch_nn_linear_t> & modules,
        std::vector<int> & schedule,
        ggml_tensor * x,
        int offset ) {
    /* Utility to apply a multi linear layer to the given input. A multi linear layer
    applies a different set of weight for each time step.

    Args:
        modules (nn.ModuleList): apply weights per step.
        schedule (list[int] or None): schedule for weight sharing.
        x (torch.Tensor): Input tensor, with shape `[B, T, C]`.
        offset (int): offset for the current time step, in particular for decoding, with
            time steps provided one by one.
    */

    if ( modules.size() == 1 ) {
        auto module = modules[0];
        auto y = torch_nn_linear( ctx, module, x );
        return y;
    }

    int T = (int) x->ne[1];
    ggml_tensor * ys = NULL;
    for ( int t = 0; t < T; t++ ) {
        int module_index = t + offset;
        if ( schedule.size() )
            module_index = schedule[module_index];

        auto x_view = ggml_view_3d( ctx, x,
            x->ne[0], 1, x->ne[2],
            x->nb[1], x->nb[2],
            t * x->nb[1] );

        auto module = modules[module_index];
        auto y = torch_nn_linear( ctx, module, x_view );

        if ( ys )
            ys = ggml_concat(ctx, ys, y, 1);
        else
            ys = y;
    }
    return ys;
}

ggml_tensor * moshi_apply_weights_per_step_gating(
        ggml_context * ctx,
        own_ptr_vector<moshi_activation_gating_t> & modules,
        std::vector<int> & schedule,
        ggml_tensor * x,
        int offset ) {
    /* Utility to apply a multi linear layer to the given input. A multi linear layer
    applies a different set of weight for each time step.

    Args:
        modules (nn.ModuleList): apply weights per step.
        schedule (list[int] or None): schedule for weight sharing.
        x (torch.Tensor): Input tensor, with shape `[B, T, C]`.
        offset (int): offset for the current time step, in particular for decoding, with
            time steps provided one by one.
    */

    if ( modules.size() == 1 ) {
        int module_index = 0;
        auto module = modules[module_index];
        auto y = moshi_activation_gating( ctx, module, x );
        return y;
    }

    int T = (int) x->ne[1];
    ggml_tensor * ys = NULL;
    for ( int t = 0; t < T; t++ ) {
        int module_index = t + offset;
        if ( schedule.size() )
            module_index = schedule[module_index];

        auto x_view = ggml_view_3d( ctx, x,
            x->ne[0], 1, x->ne[2],
            x->nb[1], x->nb[2],
            t * x->nb[1] );

        auto module = modules[module_index];
        auto y = moshi_activation_gating( ctx, module, x_view );

        if ( ys )
            ys = ggml_concat( ctx, ys, y, 1 );
        else
            ys = y;
    }
    return ys;
}


struct moshi_kv_cache_state_t {
    ggml_tensor * keys;
    ggml_tensor * values;
};

#define CACHE_BF16

moshi_kv_cache_state_t * moshi_kv_cache_state(
        StateContext * state_ctx,
        int dim_per_head,
        int capacity,
        int num_heads,
        int batch_size ) {
    auto states = new moshi_kv_cache_state_t;
    ggml_type type = state_ctx->kv_cache_type;

    if (ggml_is_quantized(type)) {
        int blck_size = ggml_blck_size(type);
        if (dim_per_head % blck_size != 0) {
            static bool warned = false;
            if (!warned) {
                fprintf(stderr, "warning: KV cache type %s has block size %d, which is incompatible with head dimension %d. Falling back to q4_0 placeholder.\n",
                        ggml_type_name(type), blck_size, dim_per_head);
                warned = true;
            }
            type = GGML_TYPE_Q4_0;
        }
    }

    int dim_padded = dim_per_head;

    NE ne = { dim_padded, capacity, num_heads, batch_size };
    if (type == GGML_TYPE_BF16 || type == GGML_TYPE_F16) {
        state_ctx->fill16( ne, type, 0, &states->keys );
        state_ctx->fill16( ne, type, 0, &states->values );
    } else if (type == GGML_TYPE_F32) {
        state_ctx->fill( ne, 0.f, &states->keys );
        state_ctx->fill( ne, 0.f, &states->values );
    } else {
        state_ctx->fill_quant( ne, type, &states->keys );
        state_ctx->fill_quant( ne, type, &states->values );
    }
    return states;
}

std::tuple<ggml_tensor*,ggml_tensor*> moshi_kv_cache_insert_kv(
        ggml_context * ctx,
        ggml_tensor * keys,
        ggml_tensor * values,
        int index,
        ggml_tensor * k,
        ggml_tensor * v ) {
    int T = (int) k->ne[1];
    int capacity = (int) keys->ne[1];
    index = index % capacity;
    assert( (index % T) == 0 );
    // keys update cache
    auto cache_0_0 = ggml_view_4d( ctx, keys,
        keys->ne[0], // D
        T, // from context length to T
        keys->ne[2], // H
        keys->ne[3], // B
        keys->nb[1],
        keys->nb[2],
        keys->nb[3],
        keys->nb[1] * index
    );
#ifdef CACHE_BF16
    k = ggml_cast( ctx, k, GGML_TYPE_BF16 );
#endif
    cache_0_0 = ggml_cpy( ctx, k, cache_0_0 );
    keys = ggml_view_4d( ctx, cache_0_0,
        keys->ne[0], // D
        keys->ne[1], // context
        keys->ne[2], // H
        keys->ne[3], // B
        keys->nb[1],
        keys->nb[2],
        keys->nb[3],
        keys->nb[1] * -index
    );
    // values update cache
    auto cache_1_0 = ggml_view_4d( ctx, values,
        values->ne[0], // D
        T, // from context length to T
        values->ne[2], // H
        values->ne[3], // B
        values->nb[1],
        values->nb[2],
        values->nb[3],
        values->nb[1] * index
    );
#ifdef CACHE_BF16
    v = ggml_cast( ctx, v, GGML_TYPE_BF16 );
#endif
    cache_1_0 = ggml_cpy( ctx, v, cache_1_0 );
    values = ggml_view_4d( ctx, cache_1_0,
        values->ne[0], // D
        values->ne[1], // context
        values->ne[2], // H
        values->ne[3], // B
        values->nb[1],
        values->nb[2],
        values->nb[3],
        values->nb[1] * -index
    );
    return std::make_tuple( keys, values );
}

std::tuple<ggml_tensor*,ggml_tensor*> moshi_kv_cache_insert_kv(
        ggml_context * ctx,
        ggml_tensor * keys,
        ggml_tensor * values,
        ggml_tensor * indices,
        ggml_tensor * k,
        ggml_tensor * v ) {
    assert( indices->ne[0] == k->ne[1] ); // one index per T
    if ( k->type != GGML_TYPE_F32 ) {
        k = ggml_cast( ctx, k, GGML_TYPE_F32 );
    }
    if ( v->type != GGML_TYPE_F32 ) {
        v = ggml_cast( ctx, v, GGML_TYPE_F32 );
    }

    if ( keys->ne[0] > k->ne[0] ) {
        int dim_padded = keys->ne[0];
        int dim_per_head = k->ne[0];
        int T = k->ne[1];
        int H = k->ne[2];
        int B = k->ne[3];

        ggml_tensor * k_padded = ggml_new_tensor_4d( ctx, GGML_TYPE_F32, dim_padded, T, H, B );
        ggml_tensor * k_padded_view = ggml_view_4d( ctx, k_padded, dim_per_head, T, H, B,
            k_padded->nb[1], k_padded->nb[2], k_padded->nb[3], 0 );
        k_padded_view = ggml_cpy( ctx, k, k_padded_view );
        k = k_padded;

        ggml_tensor * v_padded = ggml_new_tensor_4d( ctx, GGML_TYPE_F32, dim_padded, T, H, B );
        ggml_tensor * v_padded_view = ggml_view_4d( ctx, v_padded, dim_per_head, T, H, B,
            v_padded->nb[1], v_padded->nb[2], v_padded->nb[3], 0 );
        v_padded_view = ggml_cpy( ctx, v, v_padded_view );
        v = v_padded;
    }

    keys = ggml_set_rows( ctx, keys, k, indices );
    values = ggml_set_rows( ctx, values, v, indices );
    return std::make_tuple( keys, values );
}

ggml_tensor * moshi_kv_cache_get_positions(
        ScratchContext & ctx,
        int end_offset,
        int capacity ) {
    auto indexes = ctx.arange( 0, (float) capacity, 1 );

    auto last_offset = end_offset - 1;
    int end_index = last_offset % capacity;
    //delta = indexes - end_index
    auto const_end_index = ctx.constant( (float)end_index );
    auto delta = ggml_sub( ctx, indexes, const_end_index );

    // We know that if `index == end_index`, then we should output `end_offset`.
    // If `index = end_index - 1` we should output `end_offset - 1`
    // If `index = end_index - n` we should output `end_offset - n`
    // Now, for `index == end_index + 1` , we actually have the oldest entry in the cache,
    // so we should output `end_index + 1 - capacity`

    // so the clamp is an inplace op
    auto capacity_mask = ggml_clamp( ctx, delta, 0, 1 );
    auto const_last_offset = ctx.constant( (float)last_offset );
    auto positions = ggml_add( ctx, delta, const_last_offset );
    positions = ggml_sub( ctx, positions, ggml_scale( ctx, capacity_mask, (float) capacity ) );

    auto one = ctx.constant( 1.f );
    indexes = ggml_neg( ctx, indexes );

    auto const_end_offset = ctx.constant( (float)end_offset );
    indexes = ggml_add( ctx, indexes, const_end_offset );

    auto valid = ggml_clamp( ctx, indexes, 0, 1 );
    positions = ggml_add( ctx, positions, one );
    positions = ggml_mul( ctx, positions, valid );
    positions = ggml_sub( ctx, positions, one );

    return positions;
}

/*************************************************************\
 *  moshi.modules.transformer.StreamingMultiheadAttention
 *
 * location in models:
 * lm.transformer.layers.0.self_attn
 * lm.transformer.layers.0.cross_attention
 * lm.depformer.layers.0.self_attn
 * mimi.decoder_transformer.transformer.layers[0].self_attn
\*************************************************************/

struct moshi_smha_t {
    int embed_dim;
    int num_heads;
    bool cross_attention;
    bool cache_cross_attention;
    bool causal;
    int rope_max_period;
    int context;
    int weights_per_step;
    std::vector<int> weights_per_step_schedule;
    own_ptr_vector<torch_nn_linear_t> in_projs;
    own_ptr_vector<torch_nn_linear_t> out_projs;
    // Route this attention's decode-shape SDPA through ggml_flash_attn_ext
    // (fused q4_0/q4_0 fattn-vec: no whole-cache V dequant, no V transpose).
    // Opt-in per consumer; the graph-build branch additionally requires
    // T==1, q4_0 K and V, unpadded head dim, ctx % FATTN_KQ_STRIDE == 0 and
    // an F16 mask, else the original chain is built. Set for the temporal
    // transformer only (Phase 2, one consumer at a time).
    bool use_flash_attn = false;
};

struct moshi_smha_state_t {
    ggml_tensor * k_cross;
    ggml_tensor * v_cross;
    own_ptr<moshi_kv_cache_state_t> kv_cache;
    ggml_tensor ** hadamard = NULL;
};

moshi_smha_state_t * moshi_smha_state( StateContext * state_ctx,
        moshi_smha_t * attn, ggml_tensor * k_cross ) {
    auto state = new moshi_smha_state_t;
    int dim_per_head = attn->embed_dim / attn->num_heads;
    int num_heads = attn->num_heads;
    if ( ! attn->cross_attention ) {
        if ( ggml_is_quantized( state_ctx->kv_cache_type ) ) {
            state_ctx->add_hadamard( dim_per_head );
        }
        int capacity = attn->context? attn->context : attn->weights_per_step;
        // fattn consumers pad the KV ring to the next FATTN_KQ_STRIDE(256)
        // multiple: the vec kernel requires n_kv % 256 == 0. Rows past the
        // live ring are never written (write indices stay % live capacity),
        // decode to zero (fill_quant zero blocks), and carry a permanent
        // -inf mask, so both attention paths weight them zero. No-op for
        // the temporal consumer at the standard -c 256.
        // Small rings only: large rings (temporal) must be native 256
        // multiples — padding those would desync the graph-path bias width
        // and break the T>1 prefill masks; non-multiples there keep the
        // documented graceful fallback instead.
        if ( attn->use_flash_attn && capacity < 256 )
            capacity = GGML_PAD( capacity, 256 );
        int batch_size = 1;
        state->kv_cache = moshi_kv_cache_state( state_ctx, dim_per_head, capacity, num_heads,
            batch_size );
        state->k_cross = NULL;
        state->v_cross = NULL;
        state->hadamard = (dim_per_head == 64) ? &state_ctx->hadamard64 : &state_ctx->hadamard128;
    } else {
        state->k_cross = NULL;
        state->v_cross = NULL;
        state->kv_cache = NULL;
        assert( k_cross );
        GGML_NE ne( dim_per_head, k_cross->ne[1], num_heads );
        state_ctx->fill( ne, 0.f, &state->k_cross );
        state_ctx->fill( ne, 0.f, &state->v_cross );
    }
    return state;
}

/*****************************************************************************\
 * BMO_ATTN_DUMP — Phase-1 numerics instrumentation (env-gated, inert when
 * unset). At graph-build time the first self-attention layer whose context
 * matches BMO_ATTN_DUMP_CTX (default 256 = the temporal transformer under
 * the standard bench -c 256) stashes its SDPA graph nodes (q, attn_bias,
 * raw attention output x) plus the persistent KV cache tensors, and marks
 * the transient nodes (and their view roots) as graph outputs so ggml-alloc
 * gives them dedicated buffers instead of recycling them for later nodes in
 * the same graph. moshi_debug_attn_dump() serializes all five post-compute.
 * Pointer stash + output flags only — arithmetic is untouched.
\*****************************************************************************/

struct moshi_attn_dump_stash_t {
    ggml_tensor * q = NULL;
    ggml_tensor * attn_bias = NULL;
    ggml_tensor * x = NULL;
    ggml_tensor * keys = NULL;
    ggml_tensor * values = NULL;
    bool armed = false;
};
moshi_attn_dump_stash_t g_moshi_attn_dump_stash;

static void moshi_attn_dump_mark_output( ggml_tensor * t ) {
    ggml_set_output( t );
    while ( t->view_src ) {
        t = t->view_src;
        ggml_set_output( t );
    }
}

static void moshi_attn_dump_stash_maybe( moshi_smha_t * attn,
        moshi_smha_state_t * state, ggml_tensor * q, ggml_tensor * attn_bias,
        ggml_tensor * x ) {
    auto & st = g_moshi_attn_dump_stash;
    if ( st.armed || ! state->kv_cache || ! attn_bias )
        return;
    const char * e = getenv( "BMO_ATTN_DUMP" );
    if ( ! e || ! e[0] )
        return;
    const char * c = getenv( "BMO_ATTN_DUMP_CTX" );
    int want_ctx = c ? atoi( c ) : 256;
    if ( attn->context != want_ctx )
        return;
    st.q = q;
    st.attn_bias = attn_bias;
    st.x = x;
    st.keys = state->kv_cache->keys;
    st.values = state->kv_cache->values;
    moshi_attn_dump_mark_output( q );
    moshi_attn_dump_mark_output( attn_bias );
    moshi_attn_dump_mark_output( x );
    st.armed = true;
}

static void moshi_attn_dump_write_one( const char * dir, const char * name,
        ggml_tensor * t, FILE * meta ) {
    fprintf( meta, "%s type=%d ne=%lld,%lld,%lld,%lld nb=%zu,%zu,%zu,%zu nbytes=%zu\n",
        name, (int) t->type,
        (long long) t->ne[0], (long long) t->ne[1],
        (long long) t->ne[2], (long long) t->ne[3],
        t->nb[0], t->nb[1], t->nb[2], t->nb[3], ggml_nbytes( t ) );
    std::vector<uint8_t> buf( ggml_nbytes( t ) );
    ggml_backend_tensor_get( t, buf.data(), 0, buf.size() );
    std::string path = std::string( dir ) + "/" + name + ".bin";
    FILE * f = fopen( path.c_str(), "wb" );
    if ( ! f ) {
        fprintf( stderr, "moshi_debug_attn_dump: cannot open %s\n", path.c_str() );
        return;
    }
    fwrite( buf.data(), 1, buf.size(), f );
    fclose( f );
}

void moshi_debug_attn_dump( const char * dir ) {
    auto & st = g_moshi_attn_dump_stash;
    if ( ! st.armed ) {
        fprintf( stderr, "moshi_debug_attn_dump: stash not armed\n" );
        return;
    }
    std::string meta_path = std::string( dir ) + "/meta.txt";
    FILE * meta = fopen( meta_path.c_str(), "w" );
    if ( ! meta ) {
        fprintf( stderr, "moshi_debug_attn_dump: cannot open %s\n", meta_path.c_str() );
        return;
    }
    moshi_attn_dump_write_one( dir, "q", st.q, meta );
    moshi_attn_dump_write_one( dir, "attn_bias", st.attn_bias, meta );
    moshi_attn_dump_write_one( dir, "x", st.x, meta );
    moshi_attn_dump_write_one( dir, "keys", st.keys, meta );
    moshi_attn_dump_write_one( dir, "values", st.values, meta );
    fclose( meta );
}

void init( ScratchContext * scratch_ctx, moshi_smha_state_t * state,
        moshi_smha_t * attn, ggml_tensor * condition_cross ) {
    if ( condition_cross && attn->cache_cross_attention ) {
        ScratchContext &ctx = *scratch_ctx;

        int H = attn->num_heads;
        auto in_proj = attn->in_projs[0];
        int dim = (int) in_proj->weight->ne[1] / 3;
        int dim2 = dim * 2;

        auto kv = torch_nn_linear_view( ctx, in_proj, dim, dim2, condition_cross );

        //k, v = rearrange(kv, "b t (p h d) -> p b h t d", p=2, h=attn->num_heads)
        auto k = ggml_view_3d( ctx, kv,
            kv->ne[0] / 2,
            kv->ne[1],
            kv->ne[2],
            kv->nb[1],
            kv->nb[2],
            0 );
        // b t (h d) -> b t h d
        k = ggml_cont( ctx, k );
        k = ggml_reshape_4d( ctx, k,
            k->ne[0] / H,
            H,
            k->ne[1],
            k->ne[2] );
        // b t h d -> b h t d
        k = ggml_permute( ctx, k, 0, 2, 1, 3 );

        auto v = ggml_view_3d( ctx, kv,
            kv->ne[0] / 2,
            kv->ne[1],
            kv->ne[2],
            kv->nb[1],
            kv->nb[2],
            kv->nb[1] / 2 );
        // b t (h d) -> b t h d
        v = ggml_cont( ctx, v );
        v = ggml_reshape_4d( ctx, v,
            v->ne[0] / H,
            H,
            v->ne[1],
            v->ne[2] );
        // b t h d -> b h t d
        v = ggml_permute( ctx, v, 0, 2, 1, 3 );

        k = ggml_cpy( ctx, k, state->k_cross );
        v = ggml_cpy( ctx, v, state->v_cross );
        ctx.build_forward_expand( k );
        ctx.build_forward_expand( v );
        ctx.compute();
    }
}

ggml_tensor * get_attn_bias( GraphContext & ctx, bias_pattern_t * pattern,
        int capacity, int64_t T, int64_t offset ) {
    if ( ! pattern->tensor ) {
        create_bias_pattern( ctx.backend, *pattern, capacity, (int) T, 0, -INFINITY );
    }
    return bias_pattern_index( ctx, *pattern, (int) offset );
}

// utility that can be done once and shared across layers
ggml_tensor * calculate_attn_bias( ScratchContext & ctx, moshi_smha_t * attn,
        int64_t T, int64_t noffset, bias_pattern_t * pattern = NULL ) {
    if ( ! attn->causal )
        return NULL;

    ggml_tensor * pos_k;
    assert( !attn->cross_attention );
    int capacity = attn->context? attn->context : attn->weights_per_step;

    if ( pattern ) {
        if ( ! pattern->tensor ) {
            //create_bias_pattern( ctx.backend, *pattern, capacity, T );
            create_bias_pattern( ctx.backend, *pattern, capacity, (int) T, 0, -INFINITY );
        }
        return bias_pattern_index( ctx, *pattern, (int) noffset );
    }

    pos_k = moshi_kv_cache_get_positions( ctx, (int)( noffset + T ), (int) capacity );

    auto offset = ctx.constant( (float)noffset );
    auto pos_q = ggml_add( ctx, ctx.arange( 0, (float) T, 1 ), offset );
    pos_q = ggml_view_2d( ctx, pos_q, 1, T, pos_q->nb[0], 0 );
    pos_q = ggml_repeat_4d( ctx, pos_q,
        pos_k->ne[0],
        pos_q->ne[1],
        pos_q->ne[2],
        pos_q->ne[3] );
    auto delta = ggml_sub( ctx, pos_q, pos_k );

    auto one = ctx.constant( 1.f );
    auto delta_mask = ggml_clamp( ctx, ggml_add( ctx, delta, one ), 0, 1 );
    auto pos_k_mask = ggml_clamp( ctx, ggml_add( ctx, pos_k, one ), 0, 1 );
    auto attn_bias = ggml_mul( ctx, delta_mask, pos_k_mask );
    if ( attn->context ) {
        auto context = ctx.constant( (float)attn->context );
        auto context_mask = ggml_clamp( ctx, ggml_add( ctx,
            ggml_neg( ctx, delta ), context ), 0, 1 );
        attn_bias = ggml_mul( ctx, attn_bias, context_mask );
    }
    return attn_bias;
}

ggml_tensor * moshi_streaming_multihead_attention(
        GraphContext & ctx,
        moshi_smha_t * attn,
        moshi_smha_state_t * state,
        ggml_tensor * indices,
        int offset,
        ggml_tensor * query,
        ggml_tensor * key,
        /*ggml_tensor * value,*/
        ggml_tensor * attn_bias = NULL,
        timestep_embedding_t * tsemb = NULL
    ) {
    CAPTURE_GROUP( "multihead_attention" );

    // the offset should only matter to depformers, which can be graphed at
    // a higher level because it only calls the graph a few times.
    assert( attn->weights_per_step_schedule.size() == 0 || offset < attn->weights_per_step_schedule.size() );
    assert( attn->weights_per_step_schedule.size() > 0 || attn->in_projs.size() == 1 || offset < attn->in_projs.size() );
    assert( attn->weights_per_step_schedule.size() > 0 || attn->out_projs.size() == 1 || offset < attn->out_projs.size() );

    int T = (int) query->ne[1];
    int H = attn->num_heads;

    ggml_tensor * q;
    ggml_tensor * k;
    ggml_tensor * v;

    if ( attn->cross_attention ) {
        //assert len(attn->in_projs) == 1
        auto in_proj = attn->in_projs[0];
        //assert in_proj.bias is None
        //assert isinstance(in_proj, nn.Linear)
        int dim = (int) in_proj->weight->ne[1] / 3;
        //int dim2 = dim * 2;
        //q = nn.functional.linear(query, in_proj.weight[:dim])
        //q = rearrange(q, "b t (h d) -> b h t d", h=attn->num_heads)
        q = torch_nn_linear_view( ctx, in_proj, 0, dim, query );

        k = state->k_cross;
        v = state->v_cross;
    } else {
        auto projected = moshi_apply_weights_per_step_linear( ctx,
            attn->in_projs, attn->weights_per_step_schedule,
            query, offset );

        //q, k, v = rearrange(
        //    projected, "b t (p h d) -> p b h t d", p=3, h=attn->num_heads
        //)

        q = ggml_view_3d( ctx, projected,
            projected->ne[0] / 3,
            projected->ne[1],
            projected->ne[2],
            projected->nb[1],
            projected->nb[2],
            0 );
        q = ggml_cont( ctx, q );

        k = ggml_view_3d( ctx, projected,
            projected->ne[0] / 3,
            projected->ne[1],
            projected->ne[2],
            projected->nb[1],
            projected->nb[2],
            projected->nb[1] / 3 );
        // b t (h d) -> b t h d
        k = ggml_cont( ctx, k );
        k = ggml_reshape_4d( ctx, k,
            k->ne[0] / H,
            H,
            k->ne[1],
            k->ne[2] );
        // b t h d -> b h t d
        k = ggml_permute( ctx, k, 0, 2, 1, 3 );

        v = ggml_view_3d( ctx, projected,
            projected->ne[0] / 3,
            projected->ne[1],
            projected->ne[2],
            projected->nb[1],
            projected->nb[2],
            projected->nb[1] * 2 / 3 );
        // b t (h d) -> b t h d
        v = ggml_cont( ctx, v );
        v = ggml_reshape_4d( ctx, v,
            v->ne[0] / H,
            H,
            v->ne[1],
            v->ne[2] );
        // b t h d -> b h t d
        v = ggml_permute( ctx, v, 0, 2, 1, 3 );
    }

    // b t (h d) -> b t h d
    q = ggml_reshape_4d( ctx, q,
        q->ne[0] / H,
        H,
        q->ne[1],
        q->ne[2] );
    // b t h d -> b h t d
    q = ggml_permute( ctx, q, 0, 2, 1, 3 );

    if ( attn->rope_max_period ) {
        std::tie(q, k) = moshi_apply_rope( ctx, q, k, tsemb, false );
    }

    ggml_tensor * hadamard = state->hadamard ? *state->hadamard : NULL;

    if ( hadamard ) {
        q = ggml_mul_mat( ctx, hadamard, ggml_cont( ctx, q ) );
        k = ggml_mul_mat( ctx, hadamard, ggml_cont( ctx, k ) );
        v = ggml_mul_mat( ctx, hadamard, ggml_cont( ctx, v ) );
    }

    if ( attn->causal && ! attn->cross_attention ) {
        assert( k->ne[1] == T );

        std::tie( k, v ) = moshi_kv_cache_insert_kv( ctx,
            state->kv_cache->keys, state->kv_cache->values,
            indices, k, v );
    }

    // fattn fast path (Phase 2, flag-gated per consumer): fused attention
    // over the native q4_0 K/V ring — no whole-cache V dequant, no V
    // transpose. Conditions mirror ggml_cuda_get_best_fattn_kernel's
    // vec-kernel requirements on this platform (D=64/128 instances exist for
    // q4_0/q4_0; ctx must be a FATTN_KQ_STRIDE=256 multiple; T==1 decode
    // shape; F16 additive mask). Anything else builds the original chain.
    bool use_fattn = attn->use_flash_attn
        && q->ne[1] == 1
        && k->type == GGML_TYPE_Q4_0
        && v->type == GGML_TYPE_Q4_0
        && k->ne[0] == q->ne[0]
        && ( k->ne[1] % 256 ) == 0
        && attn_bias && attn_bias->type == GGML_TYPE_F16;

    ggml_tensor * x = NULL;
    if ( use_fattn ) {
        float kq_scale = 1.f / sqrtf( (float) q->ne[0] );
        x = ggml_flash_attn_ext( ctx, q, k, v, attn_bias, kq_scale, 0.f, 0.f );
        // fattn output is [D, H, T, B] contiguous — d fastest, then h, which
        // IS the "b t (h d)" order; reshape only, no transpose.
        if ( hadamard ) {
            x = ggml_mul_mat( ctx, hadamard, x );
        }
        x = ggml_reshape_3d( ctx, x,
            x->ne[0] * x->ne[1],
            x->ne[2],
            x->ne[3] );
    } else {

    if ( k->type != q->type ) {
        if ( ggml_is_quantized( k->type ) ) {
            // For future 2-bit / custom-2bit types, we might need to dequantize K on the read path
            // to avoid softmax saturation or if direct MM is not supported.
            if ( k->type == GGML_TYPE_Q2_K ) {
                ggml_tensor * k_f32 = ggml_cast( ctx, k, GGML_TYPE_F32 );
                k = (q->type == GGML_TYPE_F32) ? k_f32 : ggml_cast( ctx, k_f32, q->type );
            }
        } else {
            k = ggml_cast( ctx, k, q->type );
        }
    }
    if ( v->type != q->type ) {
        if ( ggml_is_quantized( v->type ) ) {
            ggml_tensor * v_f32 = ggml_cast( ctx, v, GGML_TYPE_F32 );
            v = (q->type == GGML_TYPE_F32) ? v_f32 : ggml_cast( ctx, v_f32, q->type );
        } else {
            v = ggml_cast( ctx, v, q->type );
        }
    }

    if ( k->ne[0] > q->ne[0] ) {
        int dim_per_head = q->ne[0];
        k = ggml_view_4d( ctx, k, dim_per_head, k->ne[1], k->ne[2], k->ne[3],
            k->nb[1], k->nb[2], k->nb[3], 0 );
        v = ggml_view_4d( ctx, v, dim_per_head, v->ne[1], v->ne[2], v->ne[3],
            v->nb[1], v->nb[2], v->nb[3], 0 );
    }

    assert( attn_bias || ! attn->causal );

    //x = nn.functional.scaled_dot_product_attention(q, k, v, attn_bias, dropout_p=0.0)
    x = torch_nn_functional_scaled_dot_product_attention_custom( ctx,
        q, k, v, attn_bias );//, dropout_p=0.0);

    moshi_attn_dump_stash_maybe( attn, state, q, attn_bias, x );

    if ( hadamard ) {
        x = ggml_mul_mat( ctx, hadamard, ggml_cont( ctx, x ) );
    }

    //x = rearrange(x, "b h t d -> b t (h d)")
    // b h t d -> b t h d
    auto x2 = ggml_cont( ctx, ggml_permute( ctx, x, 0, 2 ,1 ,3 ) );
    // b t h d -> b t (h d)
    x = ggml_reshape_3d( ctx, x2,
        x2->ne[0] * x2->ne[1],
        x2->ne[2],
        x2->ne[3] );

    }

    x = moshi_apply_weights_per_step_linear( ctx,
        attn->out_projs, attn->weights_per_step_schedule,
        x, offset );

    return x;
}

// doesn't need or use an offset
ggml_tensor * moshi_streaming_multihead_attention(
        GraphContext & ctx,
        moshi_smha_t * attn,
        moshi_smha_state_t * state,
        ggml_tensor * indices,
        ggml_tensor * query,
        ggml_tensor * key,
        /*ggml_tensor * value,*/
        ggml_tensor * attn_bias = NULL,
        timestep_embedding_t * tsemb = NULL
    ) {
    CAPTURE_GROUP( "multihead_attention" );

    assert( attn->weights_per_step_schedule.size() == 0 );
    assert( attn->in_projs.size() == 1 );
    assert( attn->out_projs.size() == 1 );

    int T = (int) query->ne[1];
    int H = attn->num_heads;

    ggml_tensor * q;
    ggml_tensor * k;
    ggml_tensor * v;

    if ( attn->cross_attention ) {
        //assert len(attn->in_projs) == 1
        auto in_proj = attn->in_projs[0];
        //assert in_proj.bias is None
        //assert isinstance(in_proj, nn.Linear)
        int dim = (int) in_proj->weight->ne[1] / 3;
        //q = nn.functional.linear(query, in_proj.weight[:dim])
        //q = rearrange(q, "b t (h d) -> b h t d", h=attn->num_heads)
        q = torch_nn_linear_view( ctx, in_proj, 0, dim, query );

        k = state->k_cross;
        v = state->v_cross;
    } else {
        auto projected = torch_nn_linear( ctx, attn->in_projs[0], query );

        //q, k, v = rearrange(
        //    projected, "b t (p h d) -> p b h t d", p=3, h=attn->num_heads
        //)

        q = ggml_view_3d( ctx, projected,
            projected->ne[0] / 3,
            projected->ne[1],
            projected->ne[2],
            projected->nb[1],
            projected->nb[2],
            0 );
        q = ggml_cont( ctx, q );

        k = ggml_view_3d( ctx, projected,
            projected->ne[0] / 3,
            projected->ne[1],
            projected->ne[2],
            projected->nb[1],
            projected->nb[2],
            projected->nb[1] / 3 );
        // b t (h d) -> b t h d
        k = ggml_cont( ctx, k );
        k = ggml_reshape_4d( ctx, k,
            k->ne[0] / H,
            H,
            k->ne[1],
            k->ne[2] );
        // b t h d -> b h t d
        k = ggml_permute( ctx, k, 0, 2, 1, 3 );

        v = ggml_view_3d( ctx, projected,
            projected->ne[0] / 3,
            projected->ne[1],
            projected->ne[2],
            projected->nb[1],
            projected->nb[2],
            projected->nb[1] * 2 / 3 );
        // b t (h d) -> b t h d
        v = ggml_cont( ctx, v );
        v = ggml_reshape_4d( ctx, v,
            v->ne[0] / H,
            H,
            v->ne[1],
            v->ne[2] );
        // b t h d -> b h t d
        v = ggml_permute( ctx, v, 0, 2, 1, 3 );
    }

    // b t (h d) -> b t h d
    q = ggml_reshape_4d( ctx, q,
        q->ne[0] / H,
        H,
        q->ne[1],
        q->ne[2] );
    // b t h d -> b h t d
    q = ggml_permute( ctx, q, 0, 2, 1, 3 );

    if ( attn->rope_max_period ) {
        std::tie(q, k) = moshi_apply_rope( ctx, q, k, tsemb, false );
    }

    ggml_tensor * hadamard = state->hadamard ? *state->hadamard : NULL;

    if ( hadamard ) {
        q = ggml_mul_mat( ctx, hadamard, ggml_cont( ctx, q ) );
        k = ggml_mul_mat( ctx, hadamard, ggml_cont( ctx, k ) );
        v = ggml_mul_mat( ctx, hadamard, ggml_cont( ctx, v ) );
    }

    if ( attn->causal && ! attn->cross_attention ) {
        assert( k->ne[1] == T );

        std::tie( k, v ) = moshi_kv_cache_insert_kv( ctx,
            state->kv_cache->keys, state->kv_cache->values,
            indices, k, v );
    }


    // fattn fast path (Phase 2, flag-gated per consumer): fused attention
    // over the native q4_0 K/V ring — no whole-cache V dequant, no V
    // transpose. Conditions mirror ggml_cuda_get_best_fattn_kernel's
    // vec-kernel requirements on this platform (D=64/128 instances exist for
    // q4_0/q4_0; ctx must be a FATTN_KQ_STRIDE=256 multiple; T==1 decode
    // shape; F16 additive mask). Anything else builds the original chain.
    bool use_fattn = attn->use_flash_attn
        && q->ne[1] == 1
        && k->type == GGML_TYPE_Q4_0
        && v->type == GGML_TYPE_Q4_0
        && k->ne[0] == q->ne[0]
        && ( k->ne[1] % 256 ) == 0
        && attn_bias && attn_bias->type == GGML_TYPE_F16;

    ggml_tensor * x = NULL;
    if ( use_fattn ) {
        float kq_scale = 1.f / sqrtf( (float) q->ne[0] );
        x = ggml_flash_attn_ext( ctx, q, k, v, attn_bias, kq_scale, 0.f, 0.f );
        // fattn output is [D, H, T, B] contiguous — d fastest, then h, which
        // IS the "b t (h d)" order; reshape only, no transpose.
        if ( hadamard ) {
            x = ggml_mul_mat( ctx, hadamard, x );
        }
        x = ggml_reshape_3d( ctx, x,
            x->ne[0] * x->ne[1],
            x->ne[2],
            x->ne[3] );
    } else {

    if ( k->type != q->type ) {
        if ( ggml_is_quantized( k->type ) ) {
            // For future 2-bit / custom-2bit types, we might need to dequantize K on the read path
            // to avoid softmax saturation or if direct MM is not supported.
            if ( k->type == GGML_TYPE_Q2_K ) {
                ggml_tensor * k_f32 = ggml_cast( ctx, k, GGML_TYPE_F32 );
                k = (q->type == GGML_TYPE_F32) ? k_f32 : ggml_cast( ctx, k_f32, q->type );
            }
        } else {
            k = ggml_cast( ctx, k, q->type );
        }
    }
    if ( v->type != q->type ) {
        if ( ggml_is_quantized( v->type ) ) {
            ggml_tensor * v_f32 = ggml_cast( ctx, v, GGML_TYPE_F32 );
            v = (q->type == GGML_TYPE_F32) ? v_f32 : ggml_cast( ctx, v_f32, q->type );
        } else {
            v = ggml_cast( ctx, v, q->type );
        }
    }

    if ( k->ne[0] > q->ne[0] ) {
        int dim_per_head = q->ne[0];
        k = ggml_view_4d( ctx, k, dim_per_head, k->ne[1], k->ne[2], k->ne[3],
            k->nb[1], k->nb[2], k->nb[3], 0 );
        v = ggml_view_4d( ctx, v, dim_per_head, v->ne[1], v->ne[2], v->ne[3],
            v->nb[1], v->nb[2], v->nb[3], 0 );
    }

    assert( attn_bias || ! attn->causal );

    //x = nn.functional.scaled_dot_product_attention(q, k, v, attn_bias, dropout_p=0.0)
    x = torch_nn_functional_scaled_dot_product_attention_custom( ctx,
        q, k, v, attn_bias );//, dropout_p=0.0);

    moshi_attn_dump_stash_maybe( attn, state, q, attn_bias, x );

    if ( hadamard ) {
        x = ggml_mul_mat( ctx, hadamard, ggml_cont( ctx, x ) );
    }

    //x = rearrange(x, "b h t d -> b t (h d)")
    // b h t d -> b t h d
    auto x2 = ggml_cont( ctx, ggml_permute( ctx, x, 0, 2 ,1 ,3 ) );
    // b t h d -> b t (h d)
    x = ggml_reshape_3d( ctx, x2,
        x2->ne[0] * x2->ne[1],
        x2->ne[2],
        x2->ne[3] );

    }

    x = torch_nn_linear( ctx, attn->out_projs[0], x );

    return x;
}

ggml_tensor * moshi_streaming_multihead_cross_attention(
        GraphContext & ctx,
        moshi_smha_t * attn,
        moshi_smha_state_t * state,
        ggml_tensor * query
    ) {
    CAPTURE_GROUP( "multihead_cross_attention" );

    int T = (int) query->ne[1];
    int H = attn->num_heads;

    assert( attn->cross_attention );
    assert( ! attn->causal );
    assert( attn->in_projs.size() == 1 );
    assert( attn->out_projs.size() == 1 );

    auto in_proj = attn->in_projs[0];
    int dim = (int) in_proj->weight->ne[1] / 3;
    auto q = torch_nn_linear_view( ctx, in_proj, 0, dim, query );

    auto k = state->k_cross;
    auto v = state->v_cross;

    // b t (h d) -> b t h d
    q = ggml_reshape_4d( ctx, q,
        q->ne[0] / H,
        H,
        q->ne[1],
        q->ne[2] );
    // b t h d -> b h t d
    q = ggml_permute( ctx, q, 0, 2, 1, 3 );

    //x = nn.functional.scaled_dot_product_attention(q, k, v, attn_bias, dropout_p=0.0)
    auto x = torch_nn_functional_scaled_dot_product_attention_custom( ctx,
        q, k, v, NULL );//, dropout_p=0.0);

    //x = rearrange(x, "b h t d -> b t (h d)")
    // b h t d -> b t h d
    auto x2 = ggml_cont( ctx, ggml_permute( ctx, x, 0, 2 ,1 ,3 ) );
    // b t h d -> b t (h d)
    x = ggml_reshape_3d( ctx, x2,
        x2->ne[0] * x2->ne[1],
        x2->ne[2],
        x2->ne[3] );

    x = torch_nn_linear( ctx, attn->out_projs[0], x );

    return x;
}

void get_weights( WeightLoader * loader, std::string path, moshi_smha_t * attn ) {
    if ( loader->is_gguf ) {
        if ( ! loader->custom_ctx ) {
            ggml_init_params params;
            params.mem_size = 10 * 1024 * 1024;
            params.mem_buffer = NULL;
            params.no_alloc = true;
            loader->custom_ctx = ggml_init( params );
        }
        ggml_context * view_ctx = loader->custom_ctx;

        if ( attn->in_projs.size() > 1 ) {
            std::string in_proj_name = path + "in_proj_weight";
            ggml_tensor * concat_in = loader->get_tensor( in_proj_name );
            assert( concat_in );
            int64_t ne0 = concat_in->ne[0];
            int64_t ne1 = concat_in->ne[1] / attn->in_projs.size();
            size_t nb1 = concat_in->nb[1];
            for ( size_t i = 0; i < attn->in_projs.size(); i++ ) {
                attn->in_projs[i]->weight = ggml_view_2d( view_ctx, concat_in,
                    ne0, ne1, nb1, i * ne1 * nb1 );
                attn->in_projs[i]->bias = NULL;
            }
        } else {
            for ( size_t i = 0; i < attn->in_projs.size(); i++ ) {
                std::string name = path + "in_projs." + std::to_string(i) + ".weight";
                attn->in_projs[i]->weight = loader->get_tensor( name );
                assert( attn->in_projs[i]->weight );
                attn->in_projs[i]->bias = NULL;
            }
        }
        if ( attn->out_projs.size() > 1 ) {
            std::string out_proj_name = path + "out_proj_weight";
            ggml_tensor * concat_out = loader->get_tensor( out_proj_name );
            assert( concat_out );
            int64_t ne0 = concat_out->ne[0];
            int64_t ne1 = concat_out->ne[1] / attn->out_projs.size();
            size_t nb1 = concat_out->nb[1];
            for ( size_t i = 0; i < attn->out_projs.size(); i++ ) {
                attn->out_projs[i]->weight = ggml_view_2d( view_ctx, concat_out,
                    ne0, ne1, nb1, i * ne1 * nb1 );
                attn->out_projs[i]->bias = NULL;
            }
        } else {
            for ( size_t i = 0; i < attn->out_projs.size(); i++ ) {
                std::string name = path + "out_projs." + std::to_string(i) + ".weight";
                attn->out_projs[i]->weight = loader->get_tensor( name );
                assert( attn->out_projs[i]->weight );
                attn->out_projs[i]->bias = NULL;
            }
        }
        return;
    }
    {
        auto st = loader->find( path + "in_proj_weight" );
        assert( st );
        ggml_type dtype = safetensor_get_type( st->dtype );
        ggml_type dst_dtype = loader->quantize? loader->qtype : dtype;
        int n_dims = 2;
        GGML_NE ne( st->shape[1], st->shape[0] / attn->in_projs.size() );
        for ( size_t i = 0; i < attn->in_projs.size(); i++ ) {
            loader->add_alloc( &attn->in_projs[i]->weight, n_dims, ne, dst_dtype,
                path + "in_projs." + std::to_string(i) + ".weight" );
            attn->in_projs[i]->bias = NULL;
        }
        // queue initialization
        loader->add_init( [ attn, st, dtype, dst_dtype ]( WeightLoader * loader ) {
            auto & scratch_ctx = *loader->scratch;
            auto in_proj_weight = scratch_ctx.load( loader->stf, st );
            int64_t ne0 = in_proj_weight->ne[0];
            int64_t ne1 = in_proj_weight->ne[1] / (int64_t)attn->in_projs.size();
            int64_t nb1 = in_proj_weight->nb[1];
            for ( size_t i = 0; i < attn->in_projs.size(); i++ ) {
                auto weight = attn->in_projs[i]->weight;
                assert( weight );
                auto view = ggml_view_2d( scratch_ctx, in_proj_weight,
                    ne0, ne1, nb1, i * ne1 * nb1 );
                if ( dst_dtype == dtype ) {
                    scratch_ctx.build_forward_expand( view, weight );
                } else {
                    auto cast = ggml_cast( scratch_ctx, view, dst_dtype );
                    scratch_ctx.build_forward_expand( cast, weight );
                }
            }
            scratch_ctx.compute();
        } );
    }

    {
        auto st = loader->find( path + "out_proj.weight" );
        assert( st );
        ggml_type dtype = safetensor_get_type( st->dtype );
        ggml_type dst_dtype = loader->quantize? loader->qtype : dtype;
        int n_dims = 2;
        GGML_NE ne( st->shape[1], st->shape[0] / attn->out_projs.size() );
        for ( size_t i = 0; i < attn->out_projs.size(); i++ ) {
            loader->add_alloc( &attn->out_projs[i]->weight, n_dims, ne, dst_dtype,
                path + "out_projs." + std::to_string(i) + ".weight" );
            attn->out_projs[i]->bias = NULL;
        }
        // queue initialization
        loader->add_init( [ attn, st, dtype, dst_dtype ]( WeightLoader * loader ) {
            auto & scratch_ctx = *loader->scratch;
            auto out_proj_weight = scratch_ctx.load( loader->stf, st );
            int64_t ne0 = out_proj_weight->ne[0];
            int64_t ne1 = out_proj_weight->ne[1] / (int64_t)attn->out_projs.size();
            int64_t nb1 = out_proj_weight->nb[1];
            for ( size_t i = 0; i < attn->out_projs.size(); i++ ) {
                auto weight = attn->out_projs[i]->weight;
                assert( weight );
                auto view = ggml_view_2d( scratch_ctx, out_proj_weight,
                    ne0, ne1, nb1, i * ne1 * nb1 );
                if ( dst_dtype == dtype ) {
                    scratch_ctx.build_forward_expand( view, weight );
                } else {
                    auto cast = ggml_cast( scratch_ctx, view, dst_dtype );
                    scratch_ctx.build_forward_expand( cast, weight );
                }
            }
            scratch_ctx.compute();
        } );
    }
}

/*************************************************************\
 *  moshi.modules.transformer.StreamingTransformerLayer
 *
 * location in models:
 * lm.transformer.layers.*
 * lm.depformer.layers.*
 * mimi.decoder_transformer.transformer.layers.*
\*************************************************************/

struct moshi_streaming_transformer_layer_t {
    own_ptr<moshi_rms_norm_t> norm1_rms;
    own_ptr<torch_nn_layer_norm_t> norm1;

    own_ptr<moshi_smha_t> self_attn;

    own_ptr<moshi_layer_scale_t> layer_scale_1;

    own_ptr<torch_nn_layer_norm_t> norm_cross;
    own_ptr<moshi_smha_t> cross_attention;

    own_ptr<moshi_rms_norm_t> norm2_rms;
    own_ptr<torch_nn_layer_norm_t> norm2;

    //int weights_per_step; this is asserted the same as size of the schedule
    std::vector<int> weights_per_step_schedule;
    own_ptr_vector<moshi_activation_gating_t> gating;
    own_ptr<torch_nn_linear_t> linear1;
    own_ptr<torch_nn_linear_t> linear2;

    own_ptr<moshi_layer_scale_t> layer_scale_2;
};

struct moshi_streaming_transformer_layer_state_t {
    own_ptr<moshi_smha_state_t> self_attn;
    own_ptr<moshi_smha_state_t> cross_attention;
};

moshi_streaming_transformer_layer_state_t * moshi_streaming_transformer_layer_state(
        StateContext * state_ctx,
        moshi_streaming_transformer_layer_t * layer,
        ggml_tensor * k_cross ) {
    auto states = new moshi_streaming_transformer_layer_state_t;
    states->self_attn = moshi_smha_state( state_ctx, layer->self_attn, NULL );
    if ( layer->cross_attention )
        states->cross_attention = moshi_smha_state( state_ctx,
			layer->cross_attention, k_cross );
    else
        states->cross_attention = NULL;
    return states;
}

void init( ScratchContext * ctx, moshi_streaming_transformer_layer_state_t * states,
        moshi_streaming_transformer_layer_t * layer,
        ggml_tensor * condition_cross ) {
    init( ctx, states->self_attn, layer->self_attn, NULL );
    if ( states->cross_attention )
        init( ctx, states->cross_attention, layer->cross_attention, condition_cross );
}

ggml_tensor * moshi_streaming_transformer_layer(
        GraphContext & ctx,
        moshi_streaming_transformer_layer_t * layer,
        moshi_streaming_transformer_layer_state_t * states,
        ggml_tensor * indices,
        ggml_tensor * x,
        ggml_tensor * attn_bias,
        timestep_embedding_t * tsemb ) {

    //////////// x = layer._sa_block(x)

    if (g_debug_verbose) { printf("DEBUG:   - norm1\n"); fflush(stdout); }
    ggml_tensor * nx;
    if ( layer->norm1_rms )
        nx = moshi_rms_norm(ctx, layer->norm1_rms, x);
    else
        nx = torch_nn_layer_norm(ctx, layer->norm1, x);

    if (g_debug_verbose) { printf("DEBUG:   - self_attn\n"); fflush(stdout); }
    auto update = moshi_streaming_multihead_attention( ctx,
        layer->self_attn, states->self_attn, indices,
        nx, nx, /*nx,*/ attn_bias, tsemb );

    if (g_debug_verbose) { printf("DEBUG:   - layer_scale_1\n"); fflush(stdout); }
    if ( layer->layer_scale_1 ) {
        update = moshi_layer_scale( ctx, layer->layer_scale_1, update );
    }
    x = ggml_add( ctx, x, update );

    if ( layer->cross_attention ) {
        if (g_debug_verbose) { printf("DEBUG:   - cross_attention\n"); fflush(stdout); }
        nx = torch_nn_layer_norm( ctx, layer->norm_cross, x );

        update = moshi_streaming_multihead_cross_attention( ctx,
            layer->cross_attention, states->cross_attention, nx );

        x = ggml_add( ctx, x, update );
    }

    //////////// x = layer._ff_block(x)

    if (g_debug_verbose) { printf("DEBUG:   - norm2\n"); fflush(stdout); }
    if ( layer->norm2_rms )
        nx = moshi_rms_norm( ctx, layer->norm2_rms, x );
    else
        nx = torch_nn_layer_norm( ctx, layer->norm2, x );

    if (g_debug_verbose) { printf("DEBUG:   - gating/ff\n"); fflush(stdout); }
    assert( layer->gating.size() <= 1 && layer->weights_per_step_schedule.size() == 0 );
    if ( ! layer->gating.size() ) {
        //linear1_r = layer.linear1(nx)
        auto linear1_r = torch_nn_linear( ctx, layer->linear1, nx );

        auto activated = ggml_gelu( ctx, linear1_r );

        //update = layer.linear2(activated)
        update = torch_nn_linear( ctx, layer->linear2, activated );
    } else {
        update = moshi_activation_gating( ctx, layer->gating[0], nx );
    }

    // BMO_DUMP_LAYERS instrumentation: capture this layer's gating-FFN output
    // tensor (the BMO_TIER GEMV kernel's output, pre-layer_scale/pre-residual-add)
    // in call order == layer index. Read-only registration of a tensor pointer;
    // does not alter `update` or any downstream computation.
    if ( g_bmo_dump_collecting ) {
        g_bmo_dump_layer_tensors.push_back( update );
    }

    if ( layer->layer_scale_2 ) {
        if (g_debug_verbose) { printf("DEBUG:   - layer_scale_2\n"); fflush(stdout); }
        update = moshi_layer_scale( ctx, layer->layer_scale_2, update );
    }
    x = ggml_add( ctx, x, update );

    if (g_debug_verbose) { printf("DEBUG:   - layer done\n"); fflush(stdout); }
    return x;
}

ggml_tensor * moshi_streaming_transformer_layer(
        GraphContext & ctx,
        moshi_streaming_transformer_layer_t * layer,
        moshi_streaming_transformer_layer_state_t * states,
        ggml_tensor * indices,
        int offset,
        ggml_tensor * x,
        ggml_tensor * attn_bias,
        timestep_embedding_t * tsemb ) {

    //////////// x = layer._sa_block(x)

    if (g_debug_verbose) { printf("DEBUG:   - norm1\n"); fflush(stdout); }
    ggml_tensor * nx;
    if ( layer->norm1_rms )
        nx = moshi_rms_norm(ctx, layer->norm1_rms, x);
    else
        nx = torch_nn_layer_norm(ctx, layer->norm1, x);

    if (g_debug_verbose) { printf("DEBUG:   - self_attn\n"); fflush(stdout); }
    auto update = moshi_streaming_multihead_attention( ctx,
        layer->self_attn, states->self_attn, indices, offset,
        nx, nx, /*nx,*/ attn_bias, tsemb );

    if (g_debug_verbose) { printf("DEBUG:   - layer_scale_1\n"); fflush(stdout); }
    if ( layer->layer_scale_1 ) {
        update = moshi_layer_scale( ctx, layer->layer_scale_1, update );
    }
    x = ggml_add( ctx, x, update );

    if ( layer->cross_attention ) {
        if (g_debug_verbose) { printf("DEBUG:   - cross_attention\n"); fflush(stdout); }
        nx = torch_nn_layer_norm( ctx, layer->norm_cross, x );

        update = moshi_streaming_multihead_cross_attention( ctx,
            layer->cross_attention, states->cross_attention,
            nx );

        x = ggml_add( ctx, x, update );
    }

    //////////// x = layer._ff_block(x)

    if (g_debug_verbose) { printf("DEBUG:   - norm2\n"); fflush(stdout); }
    if ( layer->norm2_rms )
        nx = moshi_rms_norm( ctx, layer->norm2_rms, x );
    else
        nx = torch_nn_layer_norm( ctx, layer->norm2, x );

    if (g_debug_verbose) { printf("DEBUG:   - gating/ff\n"); fflush(stdout); }
    if ( ! layer->gating.size() ) {
        //linear1_r = layer.linear1(nx)
        auto linear1_r = torch_nn_linear( ctx, layer->linear1, nx );

        auto activated = ggml_gelu( ctx, linear1_r );

        //update = layer.linear2(activated)
        update = torch_nn_linear( ctx, layer->linear2, activated );
    } else if ( layer->gating.size() > 1 || layer->weights_per_step_schedule.size() ) {
        update = moshi_apply_weights_per_step_gating( ctx,
            layer->gating, layer->weights_per_step_schedule,
            nx, offset );
    } else {
        update = moshi_activation_gating( ctx, layer->gating[0], nx );
    }

    if ( layer->layer_scale_2 ) {
        if (g_debug_verbose) { printf("DEBUG:   - layer_scale_2\n"); fflush(stdout); }
        update = moshi_layer_scale( ctx, layer->layer_scale_2, update );
    }
    x = ggml_add( ctx, x, update );

    if (g_debug_verbose) { printf("DEBUG:   - layer done\n"); fflush(stdout); }
    return x;
}


void get_weights( WeightLoader * loader, std::string path,
        moshi_streaming_transformer_layer_t * layer ) {
    if ( layer->norm1_rms )
        get_weights( loader, path + "norm1.", layer->norm1_rms );
    else
        get_weights( loader, path + "norm1.", layer->norm1 );

    auto orig_qtype = loader->qtype;
    if ( loader->quantize && loader->qtype == GGML_TYPE_Q2_K ) {
        loader->qtype = GGML_TYPE_Q4_K;
    }
    get_weights( loader, path + "self_attn.", layer->self_attn );

    if ( layer->layer_scale_1 )
        get_weights( loader, path + "layer_scale_1.", layer->layer_scale_1 );

    if ( layer->cross_attention ) {
        get_weights( loader, path + "norm_cross.", layer->norm_cross );
        get_weights( loader, path + "cross_attention.", layer->cross_attention );
    }
    loader->qtype = orig_qtype;

    if ( layer->norm2_rms )
        get_weights( loader, path + "norm2.", layer->norm2_rms );
    else
        get_weights( loader, path + "norm2.", layer->norm2 );

    if ( layer->gating.size() ) {
        if ( layer->weights_per_step_schedule.size() || layer->gating.size() > 1 ) {
            for ( size_t i = 0; i < layer->gating.size(); i++ ) {
                get_weights( loader, path + "gating." + std::to_string(i) + ".",
                    layer->gating[i] );
            }
        } else {
            get_weights( loader, path + "gating.", layer->gating[0] );
        }
    } else {
        auto orig_qtype = loader->qtype;
        if ( loader->quantize && loader->qtype == GGML_TYPE_Q2_K ) {
            loader->qtype = GGML_TYPE_Q4_K;
        }
        get_weights( loader, path + "linear1.", layer->linear1 );
        get_weights( loader, path + "linear2.", layer->linear2 );
        loader->qtype = orig_qtype;
    }

    if ( layer->layer_scale_2 )
        get_weights( loader, path + "layer_scale_2.", layer->layer_scale_2 );
}

/*************************************************************\
 *  moshi.modules.transformer.StreamingTransformerLayer
 *
 * location in models:
 * lm.transformer
 * lm.depformer
 * mimi.decoder_transformer.transformer
\*************************************************************/

struct moshi_streaming_transformer_t {
    int context;
    int weights_per_step;
    int capacity;
    int rope_max_period;
    int dim_per_head;
    own_ptr_vector<moshi_streaming_transformer_layer_t> layers;
    bias_pattern_t pattern;
};

struct moshi_streaming_transformer_graph_t {
    // TODO: decide if we keep this or free it
    GraphContext * ctx = NULL;
    ggml_tensor * attn_bias;
    ggml_tensor * offset;
    ggml_tensor * indices;
    ggml_tensor * x;
    ggml_tensor * result;
};

struct moshi_streaming_transformer_state_t {
    int offset;
    own_ptr_vector<moshi_streaming_transformer_layer_state_t> layers;
    moshi_streaming_transformer_graph_t graph;
};

moshi_streaming_transformer_state_t * moshi_streaming_transformer_state(
        StateContext * state_ctx,
        moshi_streaming_transformer_t * transformer,
        ggml_tensor * k_cross ) {
    auto states = new moshi_streaming_transformer_state_t;
    for (auto layer : transformer->layers) {
        states->layers.push_back(
            moshi_streaming_transformer_layer_state( state_ctx, layer, k_cross )
        );
    }
    return states;
}

void init( ScratchContext * ctx, moshi_streaming_transformer_state_t *states,
        moshi_streaming_transformer_t * m,
        ggml_tensor * condition_cross ) {
    states->offset = 0;
    for ( size_t idx = 0; idx < m->layers.size(); idx++ ) {
        init( ctx, states->layers[idx], m->layers[idx], condition_cross );
    }
}

ggml_tensor * moshi_streaming_transformer(
        GraphContext & ctx,
        moshi_streaming_transformer_t * m,
        moshi_streaming_transformer_state_t * states,
        int offset,
        ggml_tensor * attn_bias,
        timestep_embedding_t * tsemb,
        ggml_tensor * indices,
        ggml_tensor * x ) {

    for ( size_t idx = 0; idx < m->layers.size(); idx++ ) {
        CAPTURE_GROUP( "layer." + std::to_string(idx) );
        if (g_debug_verbose) { printf("DEBUG: moshi_streaming_transformer building layer %zu (first loop)\n", idx); fflush(stdout); }
        auto layer = m->layers[idx];
        auto layer_states = states->layers[idx];
        x = moshi_streaming_transformer_layer( ctx, layer, layer_states,
            indices, offset, x, attn_bias, tsemb
        );
    }

    return x;
}

ggml_tensor * moshi_streaming_transformer(
        GraphContext & ctx,
        moshi_streaming_transformer_t * m,
        moshi_streaming_transformer_state_t * states,
        ggml_tensor * attn_bias,
        timestep_embedding_t * tsemb,
        ggml_tensor * indices,
        ggml_tensor * x ) {

    for ( size_t idx = 0; idx < m->layers.size(); idx++ ) {
        CAPTURE_GROUP( "layer." + std::to_string(idx) );
        if (g_debug_verbose) { printf("DEBUG: moshi_streaming_transformer building layer %zu (second loop)\n", idx); fflush(stdout); }
        auto layer = m->layers[idx];
        auto layer_states = states->layers[idx];
        x = moshi_streaming_transformer_layer( ctx, layer, layer_states,
            indices, x, attn_bias, tsemb
        );
    }

    return x;
}

ggml_tensor * moshi_streaming_transformer(
        GraphContext & ctx,
        moshi_streaming_transformer_t * m,
        moshi_streaming_transformer_state_t * states,
        ggml_tensor * x ) {

    auto rope_max_period = m->rope_max_period;
    int64_t D = m->dim_per_head;
    int capacity = m->capacity;

    int offset = states->offset;

    int64_t T = x->ne[1];

    // fattn consumers (depformer): padded F16 masks so the vec kernel's
    // n_kv % 256 == 0 constraint is met by a ring padded to 256 slots with
    // a permanently masked tail (moshi_smha_state pads the cache to match).
    // Only the baked decode shape (T==1, offset within the live ring)
    // qualifies; anything else keeps the F32 path and the smha falls back
    // to the original chain.
    bool fattn_bias = ! m->layers.empty()
        && m->layers[0]->self_attn
        && m->layers[0]->self_attn->use_flash_attn
        && capacity < 256                 // small rings only, mirrors the cache pad
        && T == 1 && offset < 2 * capacity;
    ggml_tensor * attn_bias;
    if ( fattn_bias ) {
        if ( ! m->pattern.tensor )
            create_bias_pattern( ctx.backend, m->pattern, capacity, (int) T,
                0, -INFINITY, (int) GGML_PAD( capacity, 256 ) );
        attn_bias = ( m->pattern.padded_width > 0 )
            ? bias_pattern_index_padded_f16( ctx, m->pattern, offset )
            : get_attn_bias( ctx, &m->pattern, capacity, T, offset );
    } else {
        attn_bias = get_attn_bias( ctx, &m->pattern, capacity, T, offset );
    }

    timestep_embedding_t tsemb = { NULL, NULL };
    if ( rope_max_period ) {
        auto toffset = ctx.constant( (float)offset );
        moshi_get_timestep_embedding( ctx, (int)T, (int)D, toffset, rope_max_period, tsemb );
    }

    std::vector<int> offsets(T);
    for (int i = 0; i < offsets.size(); i++)
        offsets[i] = (offset + i) % capacity;
    NE ne = { T, 1, 1, 1 };
    auto indices = ctx.input( ne, offsets );

    x = moshi_streaming_transformer( ctx, m, states, offset, attn_bias, &tsemb, indices, x );

    states->offset += (int)T;

    return x;
}

ggml_tensor * moshi_streaming_transformer_graph_build(
        GraphContext & gctx,
        moshi_streaming_transformer_t * m,
        moshi_streaming_transformer_state_t * states,
        ggml_tensor * x ) {

    states->graph.ctx = &gctx;

    auto rope_max_period = m->rope_max_period;
    int64_t D = m->dim_per_head;
    int capacity = m->capacity;

    int64_t T = x->ne[1];

    // attn_bias
    create_bias_pattern( gctx.backend, m->pattern, capacity, (int) T, 0, -INFINITY );
    // fattn consumers need the mask in F16 (fattn-common.cuh asserts it);
    // the per-frame ggml_cpy from the F32 pattern view converts, and the
    // only values are 0/-inf — both exact in F16, so the fallback
    // soft_max_ext path reads identical bias values either way.
    bool bias_f16 = ! m->layers.empty()
        && m->layers[0]->self_attn
        && m->layers[0]->self_attn->use_flash_attn;
    states->graph.attn_bias = gctx.new_tensor(
        bias_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, GGML_NE( capacity, T ) );

    // offset for timestep_embedding
    timestep_embedding_t tsemb = { NULL, NULL };
    if ( rope_max_period ) {
        states->graph.offset = gctx.new_tensor(
            GGML_TYPE_F32, GGML_NE( 1 ) );
        moshi_get_timestep_embedding( gctx, (int)T, (int)D,
            states->graph.offset, rope_max_period, tsemb );
    } else {
        states->graph.offset = NULL;
    }

    // indices
    states->graph.indices = gctx.new_tensor(
        GGML_TYPE_I32, GGML_NE( T ) );

    return moshi_streaming_transformer( gctx,
        m, states,
        states->graph.attn_bias,
        &tsemb,
        states->graph.indices,
        x );
}

void moshi_streaming_transformer_graph_step(
        ScratchContext & ctx,
        moshi_streaming_transformer_t * m,
        moshi_streaming_transformer_state_t * states,
        int T ) {

    auto rope_max_period = m->rope_max_period;
    int64_t D = m->dim_per_head;
    int capacity = m->capacity;

    int offset = states->offset;
    states->offset += T;

    // update attn_bias
    if ( states->graph.attn_bias ) {
        auto attn_bias = bias_pattern_index( ctx, m->pattern, offset );
        attn_bias = ggml_cpy( ctx, attn_bias, states->graph.attn_bias );
        ctx.build_forward_expand( attn_bias );
    }

    // update offset
    if ( states->graph.offset ) {
        states->graph.ctx->tensor_set( states->graph.offset, (float)offset );
    }

    // update indices
    std::vector<int32_t> offsets( ggml_nelements( states->graph.indices ) );
    for (int i = 0; i < offsets.size(); i++)
        offsets[i] = (offset + i) % capacity;
    states->graph.ctx->tensor_set( states->graph.indices, offsets );
}

ggml_tensor * moshi_streaming_transformer_graph(
        ScratchContext & ctx,
        moshi_streaming_transformer_t * m,
        moshi_streaming_transformer_state_t * states,
        ggml_tensor * x ) {

    int64_t T = x->ne[1];

    if ( ! states->graph.ctx ) {
        // create graph
        states->graph.ctx = new GraphContext( 256, ctx.backend );

        states->graph.x = ggml_dup_tensor( *states->graph.ctx, x );

        auto result = moshi_streaming_transformer_graph_build(
            *states->graph.ctx, m, states, states->graph.x );

        states->graph.result = ggml_dup_tensor( *states->graph.ctx, result );
        auto result_cpy = ggml_cpy( *states->graph.ctx, result, states->graph.result );
        states->graph.ctx->build_forward_expand( result_cpy );

        states->graph.ctx->alloc();
    }

    moshi_streaming_transformer_graph_step( ctx, m, states, (int)T );

    // cpy x
    auto x_cpy = ggml_cpy( ctx, x, states->graph.x );
    ctx.build_forward_expand( x_cpy );

    // copy inputs to transformer graph
    ctx.compute();

    // compute transformer
    states->graph.ctx->compute();

    // result is static and can be used by scratch ctx
    return states->graph.result;
}

void get_weights( WeightLoader * loader, std::string path,
        moshi_streaming_transformer_t * transformer ) {
    for ( size_t i = 0; i < transformer->layers.size(); i++ ) {
        get_weights( loader, path + "layers." + std::to_string(i) + ".", transformer->layers[i] );
    }
}

/*************************************************************\
 *  moshi.modules.transformer.ProjectedTransformer
 *
 * location in models:
 * mimi.decoder_transformer
\*************************************************************/

ggml_tensor * moshi_projected_transformer(
        ScratchContext & ctx,
        moshi_streaming_transformer_state_t * states,
        moshi_streaming_transformer_t * transformer,
        ggml_tensor * x ) {
    x = ggml_cont( ctx, ggml_transpose( ctx, x ) );
    auto z = moshi_streaming_transformer( ctx, transformer, states, x );
    auto y = ggml_transpose( ctx, z );
    return y;
}

ggml_tensor * moshi_projected_transformer_graph_build(
        GraphContext & ctx,
        moshi_streaming_transformer_state_t * states,
        moshi_streaming_transformer_t * transformer,
        ggml_tensor * x ) {
    x = ggml_cont( ctx, ggml_transpose( ctx, x ) );
    auto z = moshi_streaming_transformer_graph_build( ctx, transformer, states, x );
    auto y = ggml_transpose( ctx, z );
    return y;
}

void moshi_projected_transformer_graph_step(
        ScratchContext & ctx,
        moshi_streaming_transformer_state_t * states,
        moshi_streaming_transformer_t * transformer,
        int T ) {
    moshi_streaming_transformer_graph_step( ctx, transformer, states, T );
}
