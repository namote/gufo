#ifndef GUFO_CORE_JSON_HPP_
#define GUFO_CORE_JSON_HPP_

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

namespace gufo::json {

/// Byte-string metadata preserves unescaped bytes and limits integer tokens
/// to int64/uint64. Its depth limit counts nested values, so the last value
/// may be an empty object or array. Unicode escapes are checked in both modes.
enum class ParseMode { kUtf8, kByteStrings64Bit };

namespace detail {
struct Parser;
}  // namespace detail

/// Python floats have a padded scientific exponent, and switch to it below
/// 1e-4. Compact formats switch below 1e-5 and omit exponent padding.
enum class FloatStyle { kPython, kCompact, kCompactUnsigned };

inline std::string format_float(double number,
                                FloatStyle style = FloatStyle::kPython) {
  if (!std::isfinite(number))
    throw std::invalid_argument("JSON numbers must be finite");
  if (number == 0)
    return std::signbit(number) ? "-0.0" : "0.0";

  char buffer[64];
  const auto scientific = std::to_chars(buffer, buffer + sizeof(buffer), number,
                                        std::chars_format::scientific);
  std::string text(buffer, scientific.ptr);
  const auto e = text.find('e');
  auto power = std::string_view(text).substr(e + 1);
  if (power.starts_with('+'))
    power.remove_prefix(1);
  int exponent = 0;
  std::from_chars(power.data(), power.data() + power.size(), exponent);
  if (exponent < (style == FloatStyle::kPython ? -4 : -5) || exponent >= 16) {
    if (style == FloatStyle::kPython)
      return text;
    text.resize(e + 1);
    if (exponent >= 0 && style == FloatStyle::kCompact)
      text += '+';
    return text + std::to_string(exponent);
  }

  const auto fixed = std::to_chars(buffer, buffer + sizeof(buffer), number,
                                   std::chars_format::fixed);
  text.assign(buffer, fixed.ptr);
  if (text.find('.') == std::string::npos)
    text += ".0";
  return text;
}

/// Minimal, ordered JSON value with a recursive-descent parser and serializer.
/// Object member order is preserved via a vector of (key, value) pairs.
class Value {
public:
  enum class Type : std::uint8_t {
    kNull,
    kBool,
    kNumber,
    kString,
    kArray,
    kObject
  };

  using Array = std::vector<Value>;
  using Member = std::pair<std::string, Value>;
  using Object = std::vector<Member>;

  /// How dump() and tojson() write numbers read by parse(). kCanonical
  /// spells every number from its double; kAsParsed writes the token parse()
  /// read, as llama.cpp returns tool-call arguments. Numbers built from C++
  /// values are always canonical. kCanonicalIfExact substitutes the canonical
  /// spelling per leaf only when its decimal value equals the parsed token.
  enum class Numbers : std::uint8_t {
    kCanonical,
    kAsParsed,
    kCanonicalIfExact
  };

  struct DumpOptions {
    Numbers numbers = Numbers::kCanonical;
    bool spaced = false;
    bool sort_keys = false;
    // With a float renderer, parsed integers retain their exact integer
    // value. Fractions and exponents use the supplied dialect's spelling.
    std::optional<FloatStyle> floats = std::nullopt;
  };

  Value() = default;
  Value(std::nullptr_t) {}
  Value(bool v) : type_(Type::kBool), bool_(v) {}
  Value(double v) : type_(Type::kNumber), num_(v) {}
  Value(int v) : type_(Type::kNumber), num_(static_cast<double>(v)) {}
  Value(long v) : type_(Type::kNumber), num_(static_cast<double>(v)) {}
  Value(long long v) : type_(Type::kNumber), num_(static_cast<double>(v)) {}
  Value(unsigned long long v)
      : type_(Type::kNumber), num_(static_cast<double>(v)) {}
  // Integral constructor for the widths the explicit overloads above do not
  // cover (size_t, plus narrower types such as char and short, which
  // previously converted through int). The constraints keep it from
  // duplicating those overloads on platforms where the widths coincide.
  template<
      typename T,
      typename = std::enable_if_t<
          std::is_integral_v<T> && !std::is_same_v<T, int> &&
          !std::is_same_v<T, unsigned int> && !std::is_same_v<T, long long> &&
          !std::is_same_v<T, unsigned long long> && !std::is_same_v<T, bool>>>
  Value(T v) : type_(Type::kNumber), num_(static_cast<double>(v)) {}
  Value(const char* v) : type_(Type::kString), str_(v) {}
  Value(const std::string& v) : type_(Type::kString), str_(v) {}
  Value(std::string&& v) : type_(Type::kString), str_(std::move(v)) {}

  static Value object() {
    Value v;
    v.type_ = Type::kObject;
    return v;
  }
  static Value array() {
    Value v;
    v.type_ = Type::kArray;
    return v;
  }

  Type type() const noexcept { return type_; }
  bool is_null() const noexcept { return type_ == Type::kNull; }
  bool is_bool() const noexcept { return type_ == Type::kBool; }
  bool is_number() const noexcept { return type_ == Type::kNumber; }
  bool is_string() const noexcept { return type_ == Type::kString; }
  bool is_array() const noexcept { return type_ == Type::kArray; }
  bool is_object() const noexcept { return type_ == Type::kObject; }

  // ---- Object access ----
  /// Returns the member for `key`, inserting a null value if absent.
  Value& operator[](const std::string& key) {
    if (type_ != Type::kObject) {
      type_ = Type::kObject;
      obj_.clear();
    }
    for (auto& kv : obj_) {
      if (kv.first == key)
        return kv.second;
    }
    obj_.emplace_back(key, Value());
    return obj_.back().second;
  }
  const Value* find(std::string_view key) const noexcept {
    if (type_ != Type::kObject)
      return nullptr;
    for (const auto& kv : obj_) {
      if (kv.first == key)
        return &kv.second;
    }
    return nullptr;
  }
  bool contains(const std::string& key) const noexcept {
    return find(key) != nullptr;
  }
  const Object& members() const noexcept { return obj_; }
  void append_member(std::string key, Value value) {
    if (type_ != Type::kObject) {
      type_ = Type::kObject;
      obj_.clear();
    }
    obj_.emplace_back(std::move(key), std::move(value));
  }
  /// String value of member `key` (or `def` if missing / not a string).
  std::string member_str(const std::string& key,
                         const std::string& def = "") const {
    const Value* v = find(key);
    return (v && v->is_string()) ? v->str() : def;
  }
  /// Numeric value of member `key` as size_t.
  std::size_t member_size(const std::string& key, std::size_t def = 0) const {
    const Value* v = find(key);
    return (v && v->is_number()) ? v->as_size(def) : def;
  }
  /// Numeric value of member `key` as double.
  double member_double(const std::string& key, double def = 0.0) const {
    const Value* v = find(key);
    return (v && v->is_number()) ? v->as_double(def) : def;
  }

  // ---- Array access ----
  void push_back(Value v) {
    if (type_ != Type::kArray) {
      type_ = Type::kArray;
      arr_.clear();
    }
    arr_.push_back(std::move(v));
  }
  void push_back() {
    if (type_ != Type::kArray) {
      type_ = Type::kArray;
      arr_.clear();
    }
    arr_.emplace_back();
  }
  const Array& items() const noexcept { return arr_; }
  std::size_t size() const noexcept {
    if (type_ == Type::kArray)
      return arr_.size();
    if (type_ == Type::kObject)
      return obj_.size();
    return 0;
  }
  bool empty() const noexcept { return size() == 0; }

  // ---- Typed getters (on the value itself) ----
  bool as_bool(bool def = false) const noexcept {
    return is_bool() ? bool_ : def;
  }
  double as_double(double def = 0.0) const noexcept {
    return is_number() ? num_ : def;
  }
  std::size_t as_size(std::size_t def = 0) const noexcept {
    // The largest size_t rounds up when converted to double on x86-64.
    // Compare against the exclusive power-of-two bound before conversion.
    if (!is_number() || !std::isfinite(num_) || num_ < 0.0 ||
        std::floor(num_) != num_ ||
        num_ >= std::ldexp(1.0, std::numeric_limits<std::size_t>::digits)) {
      return def;
    }
    return static_cast<std::size_t>(num_);
  }
  /// The string payload (empty string if this is not a string).
  const std::string& str() const noexcept {
    static const std::string kEmpty;
    return is_string() ? str_ : kEmpty;
  }
  /// The string payload, or `def` if not a string.
  std::string get_str(const std::string& def = "") const {
    return is_string() ? str_ : def;
  }

  const Array& require_array() const {
    if (!is_array())
      throw std::runtime_error("JSON value is not an array");
    return items();
  }
  const Object& require_object() const {
    if (!is_object())
      throw std::runtime_error("JSON value is not an object");
    return members();
  }
  const std::string& require_string() const {
    if (!is_string())
      throw std::runtime_error("JSON value is not a string");
    return str();
  }
  double require_number() const {
    if (!is_number())
      throw std::runtime_error("JSON value is not a number");
    return num_;
  }
  std::uint64_t require_uint64() const {
    return require_integer<std::uint64_t>();
  }
  std::int64_t require_int64() const { return require_integer<std::int64_t>(); }

  bool truthy() const noexcept {
    return as_bool() || as_double() != 0 || !str().empty() || size() != 0;
  }

  std::string dump(const DumpOptions& options) const {
    std::ostringstream out;
    dump_to(out, options);
    return out.str();
  }
  std::string dump(Numbers numbers = Numbers::kCanonical) const {
    return dump(DumpOptions{.numbers = numbers});
  }

  /// Jinja's spaced serialization for chat template arguments.
  std::string tojson(Numbers numbers = Numbers::kCanonical) const {
    return dump(DumpOptions{.numbers = numbers, .spaced = true});
  }

  enum class ControlBytes { kEscape, kKeepUnescaped };

  static std::string quote(std::string_view text,
                           ControlBytes control = ControlBytes::kEscape) {
    return '"' + escape(text, control) + '"';
  }

private:
  friend struct detail::Parser;

  template<class Integer>
  Integer require_integer() const {
    if (is_number()) {
      if (!str_.empty()) {
        // Read the original token to retain every bit of a 64-bit offset.
        if (str_ == "-0")
          return 0;
        Integer value;
        const auto end = str_.data() + str_.size();
        const auto result = std::from_chars(str_.data(), end, value);
        if (result.ec == std::errc{} && result.ptr == end)
          return value;
      } else {
        const double bound =
            std::ldexp(1., std::numeric_limits<Integer>::digits);
        if (std::trunc(num_) == num_ && num_ < bound &&
            num_ >= (std::numeric_limits<Integer>::is_signed ? -bound : 0.))
          return static_cast<Integer>(num_);
      }
    }
    throw std::runtime_error("JSON value is not a representable integer");
  }

  // Compare decimal values without rounding through double. Normalize to
  // signed significant digits and a base-ten exponent; no powers of ten or
  // exponent-sized buffers are needed. Unrepresentable exponents conservatively
  // keep the parsed spelling.
  static auto DecimalIdentity(std::string_view text)
      -> std::optional<std::pair<std::string, std::int64_t>> {
    const bool negative = text.starts_with('-');
    if (negative)
      text.remove_prefix(1);
    const auto exponent_at = text.find_first_of("eE");
    std::int64_t exponent = 0;
    if (exponent_at != std::string_view::npos) {
      auto power = text.substr(exponent_at + 1);
      if (power.starts_with('+'))
        power.remove_prefix(1);
      const auto [end, error] =
          std::from_chars(power.data(), power.data() + power.size(), exponent);
      if (error != std::errc{} || end != power.data() + power.size())
        return std::nullopt;
      text = text.substr(0, exponent_at);
    }
    std::string digits(text);
    if (const auto point = digits.find('.'); point != std::string::npos) {
      const auto places = static_cast<std::int64_t>(digits.size() - point - 1);
      if (exponent < std::numeric_limits<std::int64_t>::min() + places)
        return std::nullopt;
      exponent -= places;
      digits.erase(point, 1);
    }
    const auto first = digits.find_first_not_of('0');
    if (first == std::string::npos)
      return std::pair{std::string("0"), std::int64_t{0}};
    digits.erase(0, first);
    while (digits.back() == '0') {
      if (exponent == std::numeric_limits<std::int64_t>::max())
        return std::nullopt;
      digits.pop_back();
      ++exponent;
    }
    if (negative)
      digits.insert(digits.begin(), '-');
    return std::pair{std::move(digits), exponent};
  }

  // NOLINTNEXTLINE(misc-no-recursion)
  void dump_to(std::ostream& os, const DumpOptions& options) const {
    const auto numbers = options.numbers;
    switch (type_) {
      case Type::kNull:
        os << "null";
        break;
      case Type::kBool:
        os << (bool_ ? "true" : "false");
        break;
      case Type::kNumber: {
        if (options.floats) {
          if (!str_.empty() && str_.find_first_of(".eE") == std::string::npos)
            os << (str_ == "-0" ? "0" : str_);
          else
            os << format_float(num_, *options.floats);
          break;
        }
        // An integer token already suits the integer grammar. Even an exact
        // double above 2^53 may serialize with a decimal point/exponent.
        const bool parsed_integer =
            numbers == Numbers::kCanonicalIfExact &&
            str_.find_first_of(".eE") == std::string::npos;
        if (!str_.empty() &&
            (numbers == Numbers::kAsParsed || parsed_integer)) {
          os << str_;
          break;
        }
        if (!std::isfinite(num_)) {
          throw std::invalid_argument("JSON numbers must be finite");
        }
        // Integers keep their decimal spelling, as Python's json.dumps and
        // chat templates write them. The shortest round-trip form would spell
        // 100000 as 1e+05: clients that declared an integer get a float, and
        // replayed tool calls no longer match the tokens the model generated.
        constexpr double kExactIntegers = 9007199254740992.0;  // 2^53
        const bool integral = std::trunc(num_) == num_ &&
                              std::fabs(num_) <= kExactIntegers &&
                              !(num_ == 0.0 && std::signbit(num_));
        char buffer[64];
        const auto [end, error] =
            integral ? std::to_chars(buffer, buffer + sizeof(buffer),
                                     static_cast<std::int64_t>(num_))
                     : std::to_chars(buffer, buffer + sizeof(buffer), num_);
        if (error != std::errc{}) {
          throw std::runtime_error("JSON number serialization failed");
        }
        std::string spelling(buffer, end);
        // The native number grammar accepts e-7, but not e-07.
        if (const auto e = spelling.find('e'); e != std::string::npos) {
          auto digit = e + 1;
          if (spelling[digit] == '+' || spelling[digit] == '-')
            ++digit;
          while (digit + 1 < spelling.size() && spelling[digit] == '0')
            spelling.erase(digit, 1);
        }
        if (numbers == Numbers::kCanonicalIfExact && !str_.empty()) {
          const auto original = DecimalIdentity(str_);
          if (!original || original != DecimalIdentity(spelling))
            spelling = str_;
        }
        os << spelling;
        break;
      }
      case Type::kString:
        os << '"' << escape(str_) << '"';
        break;
      case Type::kArray: {
        os << '[';
        for (std::size_t i = 0; i < arr_.size(); ++i) {
          if (i)
            os << (options.spaced ? ", " : ",");
          arr_[i].dump_to(os, options);
        }
        os << ']';
        break;
      }
      case Type::kObject: {
        os << '{';
        std::vector<const Member*> sorted;
        if (options.sort_keys) {
          for (const auto& member : obj_)
            sorted.push_back(&member);
          std::stable_sort(sorted.begin(), sorted.end(),
                           [](const Member* left, const Member* right) {
                             return left->first < right->first;
                           });
        }
        for (std::size_t i = 0; i < obj_.size(); ++i) {
          if (i)
            os << (options.spaced ? ", " : ",");
          const auto& [key, value] = options.sort_keys ? *sorted[i] : obj_[i];
          os << '"' << escape(key) << (options.spaced ? "\": " : "\":");
          value.dump_to(os, options);
        }
        os << '}';
        break;
      }
    }
  }

  static std::string escape(std::string_view s,
                            ControlBytes control = ControlBytes::kEscape) {
    std::string out;
    out.reserve(s.size() + 2);
    for (const unsigned char c : s) {
      switch (c) {
        case '"':
          out += "\\\"";
          break;
        case '\\':
          out += "\\\\";
          break;
        case '\b':
          out += "\\b";
          break;
        case '\f':
          out += "\\f";
          break;
        case '\n':
          out += "\\n";
          break;
        case '\r':
          out += "\\r";
          break;
        case '\t':
          out += "\\t";
          break;
        default:
          if (c < 0x20 && control == ControlBytes::kEscape) {
            char buf[8];
            (void)std::snprintf(buf, sizeof(buf), "\\u%04x", c);
            out += buf;
          } else {
            out += static_cast<char>(c);
          }
      }
    }
    return out;
  }

  Type type_ = Type::kNull;
  bool bool_ = false;
  double num_ = 0.0;
  // A string's payload, or the validated token of a number read by parse().
  std::string str_;
  Array arr_;
  Object obj_;
};

namespace detail {
struct Parser {
  std::string_view s;
  std::size_t i = 0;
  ParseMode mode = ParseMode::kUtf8;

  [[noreturn]] void fail(const char* msg) const {
    throw std::runtime_error(std::string("JSON parse error: ") + msg);
  }
  void skip_ws() {
    while (i < s.size()) {
      const char c = s[i];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++i;
      } else {
        break;
      }
    }
  }
  // NOLINTNEXTLINE(misc-no-recursion)
  Value parse_value(std::size_t depth = 0) {
    skip_ws();
    if (i >= s.size())
      fail("unexpected end of input");
    const char c = s[i];
    if (depth > 128 ||
        (depth == 128 && mode == ParseMode::kUtf8 && (c == '{' || c == '['))) {
      fail("maximum nesting depth exceeded");
    }
    if (c == '{')
      return parse_object(depth + 1);
    if (c == '[')
      return parse_array(depth + 1);
    if (c == '"')
      return Value(parse_string());
    if (c == 't' || c == 'f')
      return parse_bool();
    if (c == 'n')
      return parse_null();
    return parse_number();
  }
  // NOLINTNEXTLINE(misc-no-recursion)
  Value parse_object(std::size_t depth) {
    Value v = Value::object();
    std::unordered_set<std::string> keys;
    ++i;  // {
    skip_ws();
    if (i < s.size() && s[i] == '}') {
      ++i;
      return v;
    }
    while (true) {
      skip_ws();
      if (i >= s.size() || s[i] != '"')
        fail("expected object key string");
      const std::string key = parse_string();
      skip_ws();
      if (i >= s.size() || s[i] != ':')
        fail("expected ':' after key");
      ++i;
      if (!keys.emplace(key).second)
        fail("duplicate object key");
      v.append_member(key, parse_value(depth));
      skip_ws();
      if (i >= s.size())
        fail("unterminated object");
      if (s[i] == ',') {
        ++i;
        continue;
      }
      if (s[i] == '}') {
        ++i;
        return v;
      }
      fail("expected ',' or '}' in object");
    }
  }
  // NOLINTNEXTLINE(misc-no-recursion)
  Value parse_array(std::size_t depth) {
    Value v = Value::array();
    ++i;  // [
    skip_ws();
    if (i < s.size() && s[i] == ']') {
      ++i;
      return v;
    }
    while (true) {
      v.push_back(parse_value(depth));
      skip_ws();
      if (i >= s.size())
        fail("unterminated array");
      if (s[i] == ',') {
        ++i;
        continue;
      }
      if (s[i] == ']') {
        ++i;
        return v;
      }
      fail("expected ',' or ']' in array");
    }
  }
  unsigned parse_hex_quad() {
    if (i + 4 > s.size())
      fail("bad \\u");
    unsigned code = 0;
    for (int k = 0; k < 4; ++k) {
      const char h = s[i++];
      code <<= 4;
      if (h >= '0' && h <= '9')
        code |= h - '0';
      else if (h >= 'a' && h <= 'f')
        code |= h - 'a' + 10;
      else if (h >= 'A' && h <= 'F')
        code |= h - 'A' + 10;
      else
        fail("bad hex");
    }
    return code;
  }
  std::string parse_string() {
    ++i;  // opening quote
    std::string out;
    while (i < s.size()) {
      const char c = s[i++];
      if (c == '"')
        return out;
      if (c == '\\') {
        if (i >= s.size())
          fail("bad escape");
        const char e = s[i++];
        switch (e) {
          case '"':
            out += '"';
            break;
          case '\\':
            out += '\\';
            break;
          case '/':
            out += '/';
            break;
          case 'b':
            out += '\b';
            break;
          case 'f':
            out += '\f';
            break;
          case 'n':
            out += '\n';
            break;
          case 'r':
            out += '\r';
            break;
          case 't':
            out += '\t';
            break;
          case 'u': {
            unsigned code = parse_hex_quad();
            if (code >= 0xD800 && code <= 0xDBFF) {
              if (i + 2 > s.size() || s[i] != '\\' || s[i + 1] != 'u')
                fail("unpaired high surrogate");
              i += 2;
              const unsigned low = parse_hex_quad();
              if (low < 0xDC00 || low > 0xDFFF)
                fail("invalid low surrogate");
              code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
            } else if (code >= 0xDC00 && code <= 0xDFFF) {
              fail("unpaired low surrogate");
            }
            if (code < 0x80) {
              out += static_cast<char>(code);
            } else if (code < 0x800) {
              out += static_cast<char>(0xC0 | (code >> 6));
              out += static_cast<char>(0x80 | (code & 0x3F));
            } else if (code < 0x10000) {
              out += static_cast<char>(0xE0 | (code >> 12));
              out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
              out += static_cast<char>(0x80 | (code & 0x3F));
            } else {
              out += static_cast<char>(0xF0 | (code >> 18));
              out += static_cast<char>(0x80 | ((code >> 12) & 0x3F));
              out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
              out += static_cast<char>(0x80 | (code & 0x3F));
            }
            break;
          }
          default:
            fail("bad escape");
        }
      } else {
        const auto lead = static_cast<unsigned char>(c);
        if (lead < 0x20)
          fail("unescaped control character");
        if (lead < 0x80 || mode == ParseMode::kByteStrings64Bit) {
          out += c;
          continue;
        }
        const unsigned length = lead >= 0xC2 && lead <= 0xDF   ? 2
                                : lead >= 0xE0 && lead <= 0xEF ? 3
                                : lead >= 0xF0 && lead <= 0xF4 ? 4
                                                               : 0;
        if (length == 0 || length - 1 > s.size() - i)
          fail("invalid UTF-8");
        for (unsigned j = 1; j < length; ++j) {
          const auto byte = static_cast<unsigned char>(s[i + j - 1]);
          if (byte < 0x80 || byte > 0xBF ||
              (j == 1 && ((lead == 0xE0 && byte < 0xA0) ||
                          (lead == 0xED && byte > 0x9F) ||
                          (lead == 0xF0 && byte < 0x90) ||
                          (lead == 0xF4 && byte > 0x8F))))
            fail("invalid UTF-8");
        }
        out.append(s.substr(i - 1, length));
        i += length - 1;
      }
    }
    fail("unterminated string");
  }
  Value parse_bool() {
    if (s.compare(i, 4, "true") == 0) {
      i += 4;
      return Value(true);
    }
    if (s.compare(i, 5, "false") == 0) {
      i += 5;
      return Value(false);
    }
    fail("bad literal");
  }
  Value parse_null() {
    if (s.compare(i, 4, "null") == 0) {
      i += 4;
      return Value();
    }
    fail("bad literal");
  }
  Value parse_number() {
    const std::size_t start = i;
    if (i < s.size() && s[i] == '-')
      ++i;
    if (i >= s.size())
      fail("bad number");
    if (s[i] == '0') {
      ++i;
      if (i < s.size() && s[i] >= '0' && s[i] <= '9')
        fail("bad number");
    } else if (s[i] >= '1' && s[i] <= '9') {
      while (i < s.size() && s[i] >= '0' && s[i] <= '9')
        ++i;
    } else {
      fail("bad number");
    }
    if (i < s.size() && s[i] == '.') {
      ++i;
      if (i >= s.size() || s[i] < '0' || s[i] > '9')
        fail("bad number");
      while (i < s.size() && s[i] >= '0' && s[i] <= '9')
        ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
      ++i;
      if (i < s.size() && (s[i] == '-' || s[i] == '+'))
        ++i;
      if (i >= s.size() || s[i] < '0' || s[i] > '9')
        fail("bad number");
      while (i < s.size() && s[i] >= '0' && s[i] <= '9')
        ++i;
    }
    const std::string tok(s.substr(start, i - start));
    double value = 0.0;
    const auto [end, error] =
        std::from_chars(tok.data(), tok.data() + tok.size(), value);
    if (error != std::errc{} || end != tok.data() + tok.size() ||
        !std::isfinite(value)) {
      fail("bad number");
    }
    Value number(value);
    number.str_ = tok;
    if (mode == ParseMode::kByteStrings64Bit &&
        tok.find_first_of(".eE") == std::string::npos) {
      number.num_ = tok.starts_with('-')
                        ? static_cast<double>(number.require_int64())
                        : static_cast<double>(number.require_uint64());
    }
    return number;
  }
};
}  // namespace detail

/// Parses `text` into a Value. Throws std::runtime_error on malformed input.
[[nodiscard]] inline Value parse(std::string_view text,
                                 ParseMode mode = ParseMode::kUtf8) {
  detail::Parser p;
  p.s = text;
  p.mode = mode;
  Value value = p.parse_value();
  p.skip_ws();
  if (p.i != text.size())
    p.fail("trailing input");
  return value;
}

inline bool try_parse(std::string_view text, Value* out,
                      std::string* error = nullptr) {
  if (error)
    error->clear();
  try {
    *out = parse(text);
    return true;
  } catch (const std::runtime_error& e) {
    if (error)
      *error = e.what();
    return false;
  }
}

}  // namespace gufo::json

#endif  // GUFO_CORE_JSON_HPP_
