#include "src/models/inkling2/text/tool_dialect.hpp"
#include "src/models/inkling2/text_entry.hpp"

namespace gufo::server::inkling2_factory {

constinit const tokenization::BlockToolDialect block_tool_dialect =
    ::inkling2::text::dialect::kBlockDialect;

}  // namespace gufo::server::inkling2_factory
