#include "src/core/text/tekken.hpp"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/text/piece_regex.hpp"

// Unit cases use a synthetic tekken-format vocabulary. With --vocab, the
// test reads tekken.json from GUFO_TEKKEN_JSON or the default model path
// and compares token IDs for fixed text with expectations computed by an
// independent Python reimplementation of rank merging over the same file;
// the test exits 77 (skipped) when the file is absent.

namespace {

using gufo::tokenization::PieceRegex;
using gufo::tokenization::TekkenTokenizer;
using Ids = std::vector<std::uint32_t>;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAILED: " << message << '\n';
    std::exit(1);
  }
}

template<class Exception>
void ExpectThrow(const std::function<void()>& run, std::string_view message) {
  try {
    run();
  } catch (const Exception&) {
    return;
  }
  Expect(false, message);
}

std::string Base64(std::string_view bytes) {
  constexpr std::string_view digits =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  for (std::size_t i = 0; i < bytes.size(); i += 3) {
    std::uint32_t block = 0;
    const std::size_t n = std::min<std::size_t>(3, bytes.size() - i);
    for (std::size_t j = 0; j < 3; ++j)
      block = (block << 8U) |
              (j < n ? static_cast<unsigned char>(bytes[i + j]) : 0U);
    for (std::size_t j = 0; j < 4; ++j)
      out.push_back(j <= n ? digits[(block >> (18U - 6U * j)) & 63U] : '=');
  }
  return out;
}

// Ranks 0..255 are the single bytes; `extra` follows from rank 256. The
// declared total keeps `listed` of the extra entries.
std::string SyntheticJson(const std::vector<std::string>& extra,
                          std::size_t listed, std::string_view pattern,
                          bool with_all_bytes = true) {
  std::string json = "{\"config\":{\"pattern\":\"";
  for (const char c : pattern) {
    if (c == '\\' || c == '"')
      json.push_back('\\');
    json.push_back(c);
  }
  json += "\",\"default_vocab_size\":" + std::to_string(3 + 256 + listed) +
          ",\"default_num_special_tokens\":3,\"version\":\"v0\"},";
  json += "\"vocab\":[";
  std::uint32_t rank = 0;
  const auto entry = [&](std::string_view bytes) {
    if (rank != 0)
      json += ',';
    json += "{\"rank\":" + std::to_string(rank++) + ",\"token_bytes\":\"" +
            Base64(bytes) + "\"}";
  };
  for (int byte = 0; byte < 256; ++byte)
    entry(with_all_bytes || byte != 'q' ? std::string(1, char(byte))
                                        : std::string("qq"));
  for (const auto& bytes : extra)
    entry(bytes);
  json +=
      "],\"special_tokens\":["
      "{\"rank\":0,\"token_str\":\"<unk>\",\"is_control\":true},"
      "{\"rank\":1,\"token_str\":\"<s>\",\"is_control\":true},"
      "{\"rank\":2,\"token_str\":\"[THINK]\",\"is_control\":false}]}";
  return json;
}

constexpr std::string_view kSyntheticPattern =
    R"( ?\p{L}+|\p{N}|\s+|[^\s\p{L}\p{N}]+)";

// Byte b has ID b + 3. Extra rank 256 + k has ID 259 + k.
const std::vector<std::string> kExtra = {"bc", "ab",  "abc", " a",
                                         "aa", "xyz", "zz"};

Ids Encode(const TekkenTokenizer& tokenizer, std::string_view text,
           TekkenTokenizer::SpecialText specials =
               TekkenTokenizer::SpecialText::kOrdinary) {
  Ids ids;
  tokenizer.Encode(text, &ids, specials);
  return ids;
}

std::string Decode(const TekkenTokenizer& tokenizer, const Ids& ids,
                   TekkenTokenizer::SpecialRender render =
                       TekkenTokenizer::SpecialRender::kSpelling) {
  std::string text;
  tokenizer.Decode(ids, &text, render);
  return text;
}

std::vector<std::string> Split(const PieceRegex& regex, std::string_view text) {
  std::vector<std::string> pieces;
  regex.Split(text,
              [&](std::string_view piece) { pieces.emplace_back(piece); });
  return pieces;
}

void TestPieceRegex() {
  // \s is the Unicode White_Space property, including U+000B and U+0085.
  Expect(Split(PieceRegex(R"(\s)"), "\x0b") == std::vector<std::string>{"\x0b"},
         "\\s matches U+000B");
  Expect(Split(PieceRegex(R"(\S+)"),
               "a\xc2\x85"
               "b") == std::vector<std::string>({"a", "b"}),
         "\\S excludes U+0085");
  Expect(Split(PieceRegex(R"([^\s]+)"),
               "a\x0b"
               "b") == std::vector<std::string>({"a", "b"}),
         "\\s inside a class");
  Expect(
      Split(PieceRegex(R"(\\s)"), "\\s s") == std::vector<std::string>{"\\s"},
      "an escaped backslash stays literal");
  // Lookahead, property classes and byte slices of multibyte text.
  Expect(Split(PieceRegex(R"(\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})))"),
               "1234567") == std::vector<std::string>({"1", "234", "567"}),
         "digit groups align to the right");
  Expect(Split(PieceRegex(R"(\p{L}+)"), "가나 다") ==
             std::vector<std::string>({"가나", "다"}),
         "slices are UTF-8 byte ranges");
  // Text between matches is not reported; malformed bytes keep their slice.
  Expect(Split(PieceRegex("a"), "xax") == std::vector<std::string>{"a"},
         "unmatched text");
  Expect(Split(PieceRegex("."),
               "\xff"
               "a") == std::vector<std::string>({"\xff", "a"}),
         "malformed UTF-8 keeps its bytes");
  ExpectThrow<std::invalid_argument>([] { PieceRegex("(unclosed"); },
                                     "a pattern that does not compile");
}

void TestSyntheticVocabulary() {
  const auto tokenizer = TekkenTokenizer::FromJson(
      SyntheticJson(kExtra, kExtra.size() - 1, kSyntheticPattern));
  Expect(tokenizer.vocab_size() == 3 + 256 + 6, "truncated vocabulary size");
  Expect(tokenizer.special_count() == 3, "special count");
  Expect(tokenizer.SpecialId("<s>") == 1U, "<s> ID");
  Expect(tokenizer.SpecialId("[THINK]") == 2U, "[THINK] ID");
  Expect(!tokenizer.SpecialId("<t>"), "unknown special");
  Expect(!tokenizer.special(2).control && tokenizer.special(1).control,
         "control flags");

  // A listed piece is one rank.
  Expect(Encode(tokenizer, "abc") == Ids{261}, "listed piece");
  // bc (rank 256) merges before ab (257), then a+bc forms abc; the lowest
  // rank first, not the leftmost pair, decides.
  Expect(Encode(tokenizer, "abcab") == Ids{261, 260}, "rank order");
  // Equal ranks merge leftmost first; aaa is not listed.
  Expect(Encode(tokenizer, "aaaa") == Ids{263, 263}, "leftmost tie");
  Expect(Encode(tokenizer, "aaa") == Ids{263, 'a' + 3}, "leftmost pair");
  // xyz is listed but neither xy nor yz is: only the whole piece reaches it.
  Expect(Encode(tokenizer, "xyz") == Ids{264}, "whole listed piece");
  Expect(Encode(tokenizer, "xyzx") == Ids{'x' + 3, 'y' + 3, 'z' + 3, 'x' + 3},
         "unreachable listed string");
  // zz is past the declared vocabulary size.
  Expect(Encode(tokenizer, "zz") == Ids{'z' + 3, 'z' + 3}, "truncation");
  // " ab": " a" (rank 259) loses to ab (257).
  Expect(Encode(tokenizer, " ab") == Ids{' ' + 3, 260}, "space prefix");
  Expect(Encode(tokenizer, "ab 12") == Ids{260, ' ' + 3, '1' + 3, '2' + 3},
         "pieces");
  Expect(Encode(tokenizer, "").empty(), "empty text");

  // Special spellings are ordinary text unless parsing is requested.
  Expect(Encode(tokenizer, "<s>ab") == Ids{'<' + 3, 's' + 3, '>' + 3, 260},
         "specials are text by default");
  Expect(Encode(tokenizer, "<s>ab[THINK]ab",
                TekkenTokenizer::SpecialText::kParse) == Ids{1, 260, 2, 260},
         "parsed specials");

  const Ids mixed{1, 260, 2, 261};
  Expect(Decode(tokenizer, mixed) == "<s>ab[THINK]abc", "decode spellings");
  Expect(Decode(tokenizer, mixed,
                TekkenTokenizer::SpecialRender::kOmitControl) == "ab[THINK]abc",
         "decode omits control tokens");
  ExpectThrow<std::out_of_range>(
      [&] { Decode(tokenizer, Ids{tokenizer.vocab_size()}); },
      "ID outside the vocabulary");
  for (const std::string_view text :
       {"abcab aaaa xyzx", "\xff\xfe ab", "가 1 b"}) {
    Expect(Decode(tokenizer, Encode(tokenizer, text)) == text, "round trip");
  }
}

void TestMalformedVocabulary() {
  const auto load = [](std::string json) {
    return [json = std::move(json)] { (void)TekkenTokenizer::FromJson(json); };
  };
  ExpectThrow<std::invalid_argument>(
      load(SyntheticJson({}, 0, kSyntheticPattern, false)), "missing byte");
  ExpectThrow<std::invalid_argument>(
      load(SyntheticJson({"ab", "ab"}, 2, kSyntheticPattern)),
      "repeated entry");
  ExpectThrow<std::invalid_argument>(
      load(SyntheticJson({}, 1, kSyntheticPattern)), "too few entries");
  ExpectThrow<std::invalid_argument>(load(SyntheticJson({}, 0, "(unclosed")),
                                     "bad pattern");
  std::string json = SyntheticJson({}, 0, kSyntheticPattern);
  const auto at = json.find("\"rank\":1,");
  ExpectThrow<std::invalid_argument>(load(json.replace(at, 9, "\"rank\":7,")),
                                     "rank out of order");
  json = SyntheticJson({}, 0, kSyntheticPattern);
  ExpectThrow<std::invalid_argument>(
      load(json.replace(json.find("AQ=="), 4, "AQ=")), "bad base64");
  json = SyntheticJson({}, 0, kSyntheticPattern);
  ExpectThrow<std::invalid_argument>(
      load(json.replace(json.find("[THINK]"), 7, "<s>")),
      "repeated special spelling");
  json = SyntheticJson({}, 0, kSyntheticPattern);
  ExpectThrow<std::invalid_argument>(
      load(json.replace(json.find("\"default_num_special_tokens\":3"), 30,
                        "\"default_num_special_tokens\":2")),
      "more specials listed than declared");
}

void TestReservedSpecials() {
  // Declared special IDs past the listed ones are reserved control tokens,
  // and the byte vocabulary starts after all of them.
  std::string json = SyntheticJson({}, 1, kSyntheticPattern);
  json.replace(json.find("\"default_num_special_tokens\":3"), 30,
               "\"default_num_special_tokens\":4");
  const auto tokenizer = TekkenTokenizer::FromJson(json);
  Expect(tokenizer.special_count() == 4 && tokenizer.vocab_size() == 260,
         "reserved special count");
  Expect(tokenizer.special(3).spelling == "<SPECIAL_3>" &&
             tokenizer.special(3).control,
         "reserved special spelling");
  Expect(Encode(tokenizer, "a") == Ids{'a' + 4}, "ID offset");
}

void TestLongRuns() {
  // Backtracking over long runs must not hit a fixed stack limit.
  const auto tokenizer = TekkenTokenizer::FromJson(SyntheticJson(
      {}, 0,
      R"([^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\s+(?!\S)|\s+|.)"));
  // Digit runs stay shorter: each 3-digit group looks ahead to the end of
  // the run, so the pattern itself is quadratic in a digit run.
  for (const auto& [fill, length] :
       {std::pair{' ', 1 << 20}, std::pair{'a', 1 << 20},
        std::pair{'7', 1 << 12}}) {
    const std::string text = std::string(length, fill) + "x";
    Expect(Decode(tokenizer, Encode(tokenizer, text)) == text, "long run");
  }
}

struct Expectation {
  std::string_view text;
  Ids ids;
};

const std::vector<Expectation> kVocabCases = {
    {"Hello, world!", {21424, 1044, 7451, 1033}},
    {"The quick brown fox jumps over the lazy dog.",
     {2599, 15327, 47938, 142486, 148678, 2584, 1327, 58479, 17234, 1046}},
    {"안녕하세요, 세계! 한국어 토큰화 시험입니다.",
     {238129, 1044, 66976, 1033, 232094, 236566, 11003, 106067, 25812, 1046}},
    {"日本語のテキストをトークン化します。カタカナとひらがな。",
     {238579, 5760, 248257, 12590, 8719, 80299, 6420, 9853, 44666, 1362, 28240,
      24149, 28240, 45739, 9017, 132753, 13443, 250220, 1362}},
    {"emoji 😀👍🏽 and flags 🇰🇷 with ZWJ 👩\xe2"
     "\x80"
     "\x8d"
     "💻",
     {109340, 55793,  1128,   84930, 1141,   138216, 1189,
      1413,   41247,  228449, 1176,  137245, 1183,   1724,
      2177,   194830, 71301,  1169,  2898,   97693,  1187}},
    {"def f(x):\x0a"
     "    return x  +  1\x0a"
     "\x0a"
     "\x0a"
     "\x09"
     "if x:\x0a"
     "\x09"
     "\x09"
     "pass   \x0a"
     "",
     {2884, 1302, 3978, 3620, 1284, 1919, 1875, 1032, 1677,  1032,  1032,
      1049, 2733, 1009, 1414, 1875, 1708, 1009, 1009, 12758, 127920}},
    {"1234567 89 0.5 1,000,000 3.14159 x2y",
     {1049, 16557, 28299, 1032, 5784, 1032, 1048, 1046,  1053, 1032, 1049, 1044,
      1860, 1044,  1860,  1032, 1051, 1046, 1963, 19286, 1875, 1050, 1121}},
    {"!!! \x3f"
     "\x3f"
     "\x3f"
     " ... --- <<<>>> {[()]} /path/to/file.txt\x0d"
     "\x0a"
     "\x0d"
     "\x0a"
     "",
     {24415, 131842, 3278, 2267, 183406, 30094, 104730, 1622, 21466, 1726, 8261,
      64119, 62725, 14734, 1013, 1010, 1013, 1010}},
    {"Pneumonoultramicroscopicsilicovolcanoconiosis",
     {1080, 39420, 4540, 1364, 1443, 54981, 75484, 2756, 79250, 1947, 1345,
      4952, 47245, 3413, 1281}},
    {"supercalifragilisticexpialidocious_antidisestablishmentarianism",
     {25566, 3432, 1414, 3587, 1324, 1422, 1854, 103218, 1778, 2608, 43902,
      1095, 1482, 138807, 205689, 1544, 20673, 5393}},
    {"CamelCaseIdentifier and HTTPServer and iPhone",
     {34248, 1314, 11723, 32638, 1413, 25318, 11559, 1413, 1607, 11320}},
    {"[INST] not a control token [/INST] <s></s>",
     {1091, 213975, 1093, 1913, 1263, 5343, 11435, 108237, 213975, 1093, 1453,
      1115, 4740, 1115, 1062}},
    {"  leading spaces and trailing   ",
     {1032, 15784, 32052, 1413, 103715, 1284}},
    {"Ünïcödé façade naïve coöperate",
     {154964, 143135, 1792, 53480, 121775, 191875, 1651, 2024, 200954, 1442}},
    {"Привет, мир! Ελληνικά العربية עברית",
     {18705, 3118, 1891, 1044, 41964, 1033, 231801, 55244, 27982, 108088,
      4448}},
    {"मानक हिन्दी, ภาษาไทย, Tiếng Việt",
     {37383, 1955, 219723, 1044, 250319, 102414, 1044, 19288, 137766, 48827}},
    {"x\x0b"
     "y\xc2"
     "\x85"
     "z\xc2"
     "\xa0"
     "w\xe3"
     "\x80"
     "\x80"
     "v",
     {1120, 1011, 1121, 1194, 1133, 1122, 11551, 1119, 43373, 1118}},
    {"a\x0a"
     "\x0a"
     "b\x0d"
     "\x0a"
     "  c   \x0a"
     "\x0a"
     "   d",
     {1097, 1266, 1098, 1013, 1010, 1032, 1274, 152062, 1256, 1261}},
    {"<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<>>>>>>>>>>>>>>>>>>>>>>>",
     {8517, 8517, 8517,   8517,   8517,   8517,   8517,   8517, 8517,
      8517, 8517, 8517,   8517,   8517,   8517,   8517,   8517, 8517,
      8517, 8517, 112092, 112092, 112092, 112092, 112092, 30094}},
    {"", {}},
    {"Mixed 한글English日本語123abc😀!\x3f"
     "",
     {219791, 10808, 47644, 41293, 238579, 9768, 36296, 86012, 1128, 127074}},
    {"        indented code block with eight spaces",
     {1358, 2648, 59215, 4830, 7960, 1724, 28559, 32052}},
    {"tab\x0b"
     "\x0b"
     "\x0b"
     "end\xc2"
     "\x85"
     "\xc2"
     "\x85"
     " z  \xe3"
     "\x80"
     "\x80"
     "\xe3"
     "\x80"
     "\x80"
     "x\xe2"
     "\x80"
     "\xa8"
     "y",
     {18742, 1011, 1011, 1011, 1459, 1194, 1133, 1194, 1133, 1539, 1256, 43373,
      43373, 1120, 1313, 1168, 1121}},
};

std::filesystem::path VocabularyPath() {
  if (const char* path = std::getenv("GUFO_TEKKEN_JSON"))
    return path;
  const char* home = std::getenv("HOME");
  return std::filesystem::path(home ? home : "") /
         "projects/models/llm/nemochonk-nano-95b-a7b-preview/tekken.json";
}

int TestVocabularyFile() {
  const auto path = VocabularyPath();
  if (!std::filesystem::exists(path)) {
    std::cout << "SKIP: " << path << " is absent\n";
    return 77;
  }
  const auto start = std::chrono::steady_clock::now();
  const auto tokenizer = TekkenTokenizer::FromFile(path);
  const auto load_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - start)
                           .count();
  std::cout << "loaded " << tokenizer.vocab_size() << " tokens in " << load_ms
            << " ms\n";
  Expect(tokenizer.vocab_size() == 262144, "vocabulary size");
  Expect(tokenizer.special_count() == 1000, "special count");
  const std::pair<std::string_view, std::uint32_t> specials[] = {
      {"<unk>", 0},    {"<s>", 1},          {"</s>", 2},
      {"[INST]", 3},   {"[/INST]", 4},      {"[TOOL_CALLS]", 9},
      {"[IMG]", 10},   {"[IMG_BREAK]", 12}, {"[IMG_END]", 13},
      {"[THINK]", 34}, {"[/THINK]", 35},    {"[MODEL_SETTINGS]", 36},
  };
  for (const auto& [spelling, id] : specials)
    Expect(tokenizer.SpecialId(spelling) == id, spelling);
  Expect(!tokenizer.special(34).control && !tokenizer.special(35).control &&
             tokenizer.special(3).control,
         "[THINK] and [/THINK] are not control tokens");

  for (const auto& [text, ids] : kVocabCases) {
    const Ids encoded = Encode(tokenizer, text);
    if (encoded != ids) {
      std::cerr << "IDs differ for \"" << text << "\":";
      for (const auto id : encoded)
        std::cerr << ' ' << id;
      std::cerr << '\n';
      Expect(false, "fixed text token IDs");
    }
    Expect(Decode(tokenizer, encoded) == text, "round trip");
  }
  Expect(
      Encode(tokenizer, "[INST]x[/INST]", TekkenTokenizer::SpecialText::kParse)
              .front() == 3,
      "parsed [INST]");
  Expect(Decode(tokenizer, Ids{1, 34, 1072, 35, 2},
                TekkenTokenizer::SpecialRender::kOmitControl) ==
             "[THINK]H[/THINK]",
         "decode keeps reasoning delimiters");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::string_view(argv[1]) == "--vocab")
    return TestVocabularyFile();
  TestPieceRegex();
  TestSyntheticVocabulary();
  TestMalformedVocabulary();
  TestReservedSpecials();
  TestLongRuns();
  std::cout << "tekken tokenizer unit tests passed\n";
  return 0;
}
