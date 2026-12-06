#pragma once

namespace gufo::hip::attention {

// Exclusive upper bound of an absolute-position causal row. A zero window
// admits the whole prefix, including the current token.
#if defined(__HIPCC__)
__host__ __device__
#endif
    constexpr unsigned WindowBegin(unsigned end, unsigned window) {
  return window && end > window ? end - window : 0;
}

#if defined(__HIPCC__)
__host__ __device__
#endif
    constexpr unsigned KvHead(unsigned query_head, unsigned heads_per_kv) {
  return query_head / heads_per_kv;
}

}  // namespace gufo::hip::attention
