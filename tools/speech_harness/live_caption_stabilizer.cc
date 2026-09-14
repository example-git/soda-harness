#include "tools/speech_harness/live_caption_stabilizer.h"

#include <algorithm>
#include <cctype>
#include <limits>
#include <string_view>
#include <utility>

#include "base/strings/string_util.h"
#include "base/strings/utf_string_conversion_utils.h"

namespace speech_harness {
namespace {

constexpr size_t kMaximumConfiguredUtf8Bytes = 1024 * 1024;
constexpr size_t kMaximumConfiguredUnicodeScalars = 256 * 1024;

struct TokenPiece {
  std::string text;
  size_t end_byte = 0;
};

size_t CountUnicodeScalars(std::string_view text) {
  return static_cast<size_t>(std::count_if(
      text.begin(), text.end(), [](unsigned char byte) {
        return (byte & 0xc0u) != 0x80u;
      }));
}

bool IsAsciiPunctuation(unsigned char byte) {
  return byte < 0x80u && std::ispunct(byte) != 0;
}

bool IsAsciiWhitespace(unsigned char byte) {
  return byte < 0x80u && std::isspace(byte) != 0;
}

bool AttachesToPrevious(unsigned char byte) {
  switch (byte) {
    case '.':
    case ',':
    case '!':
    case '?':
    case ':':
    case ';':
    case '%':
    case ')':
    case ']':
    case '}':
      return true;
    default:
      return false;
  }
}

bool OpensAttachedText(unsigned char byte) {
  return byte == '(' || byte == '[' || byte == '{' || byte == '/';
}

std::string NormalizeCaptionSpacing(std::string_view text) {
  std::string normalized;
  normalized.reserve(text.size());
  bool pending_space = false;
  for (unsigned char byte : text) {
    if (IsAsciiWhitespace(byte)) {
      pending_space = !normalized.empty();
      continue;
    }
    if (pending_space && !normalized.empty() && !AttachesToPrevious(byte) &&
        !OpensAttachedText(static_cast<unsigned char>(normalized.back()))) {
      normalized.push_back(' ');
    }
    pending_space = false;
    normalized.push_back(static_cast<char>(byte));
  }
  return normalized;
}

bool IsUnicodeCaptionDelimiter(base_icu::UChar32 code_point) {
  switch (code_point) {
    case 0x00ab:  // LEFT-POINTING DOUBLE ANGLE QUOTATION MARK
    case 0x00bb:  // RIGHT-POINTING DOUBLE ANGLE QUOTATION MARK
    case 0x2013:  // EN DASH
    case 0x2014:  // EM DASH
    case 0x2018:  // LEFT SINGLE QUOTATION MARK
    case 0x2019:  // RIGHT SINGLE QUOTATION MARK
    case 0x201c:  // LEFT DOUBLE QUOTATION MARK
    case 0x201d:  // RIGHT DOUBLE QUOTATION MARK
    case 0x2039:  // SINGLE LEFT-POINTING ANGLE QUOTATION MARK
    case 0x203a:  // SINGLE RIGHT-POINTING ANGLE QUOTATION MARK
      return true;
    default:
      return false;
  }
}

bool IsUnicodeSentenceTerminator(base_icu::UChar32 code_point) {
  return code_point == 0x2026 || code_point == 0x3002 ||
         code_point == 0xff01 || code_point == 0xff0e ||
         code_point == 0xff1f;
}

void CapitalizeCaptionSentences(std::string* text) {
  bool capitalize_next = true;
  for (size_t index = 0; index < text->size(); ++index) {
    const size_t code_point_start = index;
    base_icu::UChar32 code_point = 0;
    if (!base::ReadUnicodeCharacter(*text, &index, &code_point)) {
      return;
    }
    if (code_point > 0x7f) {
      if (IsUnicodeSentenceTerminator(code_point)) {
        capitalize_next = true;
      } else if (!IsUnicodeCaptionDelimiter(code_point)) {
        capitalize_next = false;
      }
      continue;
    }

    const unsigned char byte = static_cast<unsigned char>(code_point);
    if (std::isalpha(byte) != 0) {
      if (capitalize_next && std::islower(byte) != 0) {
        (*text)[code_point_start] = static_cast<char>(std::toupper(byte));
      }
      capitalize_next = false;
      continue;
    }
    if (std::isdigit(byte) != 0) {
      capitalize_next = false;
      continue;
    }
    if (byte == '.' || byte == '!' || byte == '?') {
      capitalize_next = true;
    }
  }
}

bool EndsWith(std::string_view text, std::string_view suffix) {
  return text.size() >= suffix.size() &&
         text.substr(text.size() - suffix.size()) == suffix;
}

size_t ClosingDelimiterByteCount(std::string_view text) {
  if (text.empty()) {
    return 0;
  }
  const unsigned char last = static_cast<unsigned char>(text.back());
  if (last == '\'' || last == '"' || last == ')' || last == ']' ||
      last == '}') {
    return 1;
  }
  constexpr std::string_view kUnicodeClosers[] = {
      "\xC2\xBB",      // RIGHT-POINTING DOUBLE ANGLE QUOTATION MARK
      "\xE2\x80\x99",  // RIGHT SINGLE QUOTATION MARK
      "\xE2\x80\x9D",  // RIGHT DOUBLE QUOTATION MARK
      "\xE2\x80\xBA",  // SINGLE RIGHT-POINTING ANGLE QUOTATION MARK
  };
  for (std::string_view closer : kUnicodeClosers) {
    if (EndsWith(text, closer)) {
      return closer.size();
    }
  }
  return 0;
}

bool EndsWithTerminalPunctuation(std::string_view text) {
  if (text.empty()) {
    return false;
  }
  const char last = text.back();
  if (last == '.' || last == '!' || last == '?') {
    return true;
  }
  constexpr std::string_view kUnicodeTerminators[] = {
      "\xE2\x80\xA6",  // HORIZONTAL ELLIPSIS
      "\xE3\x80\x82",  // IDEOGRAPHIC FULL STOP
      "\xEF\xBC\x81",  // FULLWIDTH EXCLAMATION MARK
      "\xEF\xBC\x8E",  // FULLWIDTH FULL STOP
      "\xEF\xBC\x9F",  // FULLWIDTH QUESTION MARK
  };
  return std::ranges::any_of(kUnicodeTerminators,
                            [text](std::string_view terminator) {
                              return EndsWith(text, terminator);
                            });
}

void AppendFinalPeriod(std::string* text) {
  size_t insertion = text->size();
  while (insertion > 0) {
    const size_t closing_bytes =
        ClosingDelimiterByteCount(std::string_view(*text).substr(0, insertion));
    if (closing_bytes == 0) {
      break;
    }
    insertion -= closing_bytes;
  }
  if (insertion == 0) {
    return;
  }
  const std::string_view before_closers(text->data(), insertion);
  if (EndsWithTerminalPunctuation(before_closers)) {
    return;
  }
  char& last = (*text)[insertion - 1];
  if (last == ',' || last == ';' || last == ':') {
    last = '.';
    return;
  }
  text->insert(insertion, 1, '.');
}

std::string NormalizedToken(std::string_view token) {
  if (!token.empty() && token.back() == ' ') {
    token.remove_suffix(1);
  }
  return std::string(token);
}

std::vector<TokenPiece> Tokenize(std::string_view text) {
  std::vector<TokenPiece> tokens;
  size_t position = 0;
  while (position < text.size()) {
    if (text[position] == ' ') {
      tokens.push_back({" ", position + 1});
      ++position;
      continue;
    }
    const size_t token_start = position;
    while (position < text.size() && text[position] != ' ') {
      ++position;
    }
    const std::string_view token = text.substr(token_start, position - token_start);
    if (!token.empty() &&
        IsAsciiPunctuation(static_cast<unsigned char>(token.back()))) {
      if (token.size() > 1) {
        tokens.push_back(
            {std::string(token.substr(0, token.size() - 1)), position - 1});
      }
      tokens.push_back({std::string(token.substr(token.size() - 1)), position});
    } else {
      tokens.push_back({std::string(token), position});
    }
  }
  return tokens;
}

LiveCaptionStabilizerUpdate Invalid(std::string diagnostic) {
  LiveCaptionStabilizerUpdate update;
  update.status = LiveCaptionStabilizerStatus::kInvalid;
  update.diagnostic = std::move(diagnostic);
  return update;
}

}  // namespace

bool IsEnglishCaptionLanguage(std::string_view language) {
  return language.size() >= 2 &&
         (language[0] == 'e' || language[0] == 'E') &&
         (language[1] == 'n' || language[1] == 'N') &&
         (language.size() == 2 || language[2] == '-');
}

TypeValidationResult FormatCaptionDisplayText(
    std::string_view text,
    bool is_final,
    const CaptionDisplayFormatOptions& options,
    size_t max_utf8_bytes,
    size_t max_unicode_scalars,
    std::string* formatted_text) {
  if (!formatted_text || max_utf8_bytes == 0 || max_unicode_scalars == 0 ||
      max_utf8_bytes > kMaximumConfiguredUtf8Bytes ||
      max_unicode_scalars > kMaximumConfiguredUnicodeScalars) {
    return {TypeValidationStatus::kInvalidArgument,
            "Caption display formatting limits or destination are invalid."};
  }
  if (!base::IsStringUTF8(text)) {
    return {TypeValidationStatus::kInvalidArgument,
            "Caption display formatting requires valid UTF-8."};
  }

  std::string formatted =
      options.normalize_spacing ? NormalizeCaptionSpacing(text)
                                : std::string(text);
  if (formatted.empty()) {
    return {TypeValidationStatus::kInvalidArgument,
            "Caption display formatting produced empty text."};
  }
  if (options.capitalize_sentences) {
    CapitalizeCaptionSentences(&formatted);
  }
  if (is_final && options.append_period_to_final) {
    AppendFinalPeriod(&formatted);
  }
  if (formatted.size() > max_utf8_bytes ||
      CountUnicodeScalars(formatted) > max_unicode_scalars) {
    return {TypeValidationStatus::kInvalidArgument,
            "Formatted caption text exceeds its UTF-8/scalar limit."};
  }
  *formatted_text = std::move(formatted);
  return {};
}

TypeValidationResult ValidateLiveCaptionStabilizerOptions(
    const LiveCaptionStabilizerOptions& options) {
  if (options.max_utf8_bytes == 0 || options.max_unicode_scalars == 0) {
    return {TypeValidationStatus::kInvalidArgument,
            "Live Caption text limits must be positive."};
  }
  if (options.max_utf8_bytes > kMaximumConfiguredUtf8Bytes ||
      options.max_unicode_scalars > kMaximumConfiguredUnicodeScalars) {
    return {TypeValidationStatus::kInvalidArgument,
            "Live Caption text limits exceed the finite implementation cap."};
  }
  return {};
}

TypeValidationResult ValidateCaptionTextSurfaceOptions(
    const CaptionTextSurfaceOptions& options) {
  if (options.surface_id == 0) {
    return {TypeValidationStatus::kInvalidArgument,
            "Caption text surface identifier must be nonzero."};
  }
  if (options.terminal_error_reserve_bytes == 0 ||
      options.terminal_completion_reserve_bytes == 0) {
    return {TypeValidationStatus::kInvalidArgument,
            "Caption text surface terminal reservations must be positive."};
  }
  TypeValidationResult stabilizer =
      ValidateLiveCaptionStabilizerOptions(options.stabilizer);
  if (!stabilizer.ok()) {
    return stabilizer;
  }
  return ValidateQueueLimits(options.output_queue);
}

LiveCaptionStabilizer::LiveCaptionStabilizer(
    LiveCaptionStabilizerOptions options)
    : options_(options),
      configuration_validation_(ValidateLiveCaptionStabilizerOptions(options)) {}

LiveCaptionStabilizer::~LiveCaptionStabilizer() = default;

LiveCaptionStabilizerUpdate LiveCaptionStabilizer::Apply(
    const CanonicalEvent& event) {
  if (!configuration_validation_.ok()) {
    return Invalid(configuration_validation_.diagnostic);
  }
  if (failed_) {
    return Invalid("Live Caption stabilizer is already terminal.");
  }

  if (const auto* language = std::get_if<LanguageUpdate>(&event.payload)) {
    if (event.envelope.kind != CanonicalEventKind::kLanguageUpdate ||
        !ValidateLanguageTag(language->language).ok()) {
      return Invalid("Canonical Live Caption language event is invalid.");
    }
    if (language->application_status == LanguageApplicationStatus::kApplied) {
      language_ = language->language;
    }
    LiveCaptionStabilizerUpdate update;
    update.status = LiveCaptionStabilizerStatus::kIgnored;
    return update;
  }

  if (const auto* boundary = std::get_if<SegmentBoundary>(&event.payload)) {
    if (event.envelope.kind != CanonicalEventKind::kSegmentBoundary ||
        boundary->segment_id == 0 || boundary->last_revision == 0) {
      return Invalid("Canonical Live Caption segment boundary is invalid.");
    }
    if (active_segment_id_.has_value() &&
        (*active_segment_id_ != boundary->segment_id ||
         last_source_revision_ > boundary->last_revision)) {
      return Invalid(
          "Live Caption segment boundary does not match its active segment.");
    }

    LiveCaptionStabilizerUpdate update;
    update.status = LiveCaptionStabilizerStatus::kBoundaryApplied;
    if (active_segment_id_.has_value() && next_caption_revision_ > 1) {
      SegmentBoundary caption_boundary;
      caption_boundary.segment_id = *active_segment_id_;
      caption_boundary.last_revision = next_caption_revision_ - 1;
      caption_boundary.reason = boundary->reason;
      caption_boundary.next_session_frame = boundary->next_session_frame;
      update.boundary = std::move(caption_boundary);
    }
    ResetActiveSegment();
    return update;
  }

  const auto* recognition = std::get_if<RecognitionUpdate>(&event.payload);
  if (!recognition) {
    LiveCaptionStabilizerUpdate update;
    update.status = LiveCaptionStabilizerStatus::kIgnored;
    return update;
  }
  if (event.envelope.kind != CanonicalEventKind::kRecognitionUpdate ||
      event.envelope.event_id == 0 || recognition->segment_id == 0 ||
      recognition->revision == 0 || recognition->hypotheses.empty() ||
      recognition->hypotheses.front().text.empty()) {
    return Invalid("Canonical recognition update is invalid for Live Caption.");
  }
  if (!active_segment_id_.has_value()) {
    active_segment_id_ = recognition->segment_id;
    last_source_revision_ = 0;
    next_caption_revision_ = 1;
  } else if (*active_segment_id_ != recognition->segment_id) {
    return Invalid(
        "Live Caption cannot revise a different active recognition segment.");
  }
  if (recognition->revision <= last_source_revision_) {
    return Invalid("Live Caption source revision is not increasing.");
  }

  const std::string& source_text = recognition->hypotheses.front().text;
  const bool valid_utf8 = base::IsStringUTF8(source_text);
  const size_t source_scalar_count =
      valid_utf8 ? CountUnicodeScalars(source_text) : 0;
  if (!valid_utf8) {
    return Invalid("Live Caption source text is not valid UTF-8.");
  }
  if (source_text.size() > options_.max_utf8_bytes ||
      source_scalar_count > options_.max_unicode_scalars) {
    last_source_revision_ = recognition->revision;
    failed_ = true;
    StreamingError error;
    error.scope = ErrorScope::kCaption;
    error.code = ErrorCode::kCaptionSegmentLimit;
    error.diagnostic =
        "Live Caption segment exceeded its configured UTF-8/scalar limit.";
    error.terminates_surface = true;
    error.source_ranges = event.envelope.source_ranges;
    LiveCaptionStabilizerUpdate update;
    update.status = LiveCaptionStabilizerStatus::kSegmentLimit;
    update.error = std::move(error);
    return update;
  }

  const bool apply_english_formatting =
      !language_.has_value() || IsEnglishCaptionLanguage(*language_);
  const CaptionDisplayFormatOptions& display_format = options_.display_format;
  std::string input_text =
      apply_english_formatting && display_format.normalize_spacing
          ? NormalizeCaptionSpacing(source_text)
          : source_text;
  if (input_text.empty()) {
    return Invalid("Live Caption source text contains no displayable text.");
  }

  std::string output_text;
  std::optional<uint64_t> stable_token_count;
  if (recognition->is_final) {
    output_text = input_text;
  } else {
    std::vector<TokenPiece> tokens = Tokenize(input_text);
    token_candidates_.resize(tokens.size());
    for (size_t index = 0; index < tokens.size(); ++index) {
      const std::string normalized = NormalizedToken(tokens[index].text);
      TokenCandidate& candidate = token_candidates_[index];
      if (candidate.text == normalized) {
        if (candidate.frequency < std::numeric_limits<uint32_t>::max()) {
          ++candidate.frequency;
        }
      } else {
        candidate.text = normalized;
        candidate.frequency = 1;
      }
    }

    size_t current_stable_tokens = 0;
    if (options_.min_token_frequency == 0) {
      current_stable_tokens = tokens.size();
    } else {
      for (size_t index = 0; index < tokens.size(); ++index) {
        if (token_candidates_[index].frequency <
            options_.min_token_frequency) {
          break;
        }
        ++current_stable_tokens;
      }
    }
    if (current_stable_tokens >= max_stable_token_count_) {
      max_stable_token_count_ = current_stable_tokens;
      stable_text_ = current_stable_tokens == 0
                         ? std::string()
                         : input_text.substr(
                               0, tokens[current_stable_tokens - 1].end_byte);
    }
    output_text = stable_text_;
    stable_token_count = max_stable_token_count_;
  }

  if (apply_english_formatting && display_format.capitalize_sentences) {
    CapitalizeCaptionSentences(&output_text);
  }
  if (apply_english_formatting && recognition->is_final &&
      display_format.append_period_to_final) {
    AppendFinalPeriod(&output_text);
  }
  const size_t output_scalar_count = CountUnicodeScalars(output_text);
  if (output_text.size() > options_.max_utf8_bytes ||
      output_scalar_count > options_.max_unicode_scalars) {
    last_source_revision_ = recognition->revision;
    failed_ = true;
    StreamingError error;
    error.scope = ErrorScope::kCaption;
    error.code = ErrorCode::kCaptionSegmentLimit;
    error.diagnostic =
        "Formatted Live Caption text exceeded its configured UTF-8/scalar "
        "limit.";
    error.terminates_surface = true;
    error.source_ranges = event.envelope.source_ranges;
    LiveCaptionStabilizerUpdate update;
    update.status = LiveCaptionStabilizerStatus::kSegmentLimit;
    update.error = std::move(error);
    return update;
  }

  last_source_revision_ = recognition->revision;
  const bool changed =
      output_text != last_emitted_text_ || recognition->is_final;
  if (!recognition->is_final && !changed) {
    LiveCaptionStabilizerUpdate update;
    update.status = LiveCaptionStabilizerStatus::kUnchanged;
    return update;
  }
  if (next_caption_revision_ == 0 ||
      (!recognition->is_final &&
       next_caption_revision_ == std::numeric_limits<uint64_t>::max())) {
    return Invalid("Live Caption revision identifier overflowed.");
  }

  CaptionRevision revision;
  revision.caption_segment_id = recognition->segment_id;
  revision.revision = next_caption_revision_;
  last_emitted_text_ = output_text;
  revision.text = std::move(output_text);
  revision.stabilized_prefix_token_count = stable_token_count;
  revision.is_final = recognition->is_final;
  revision.source_recognition_event_id = event.envelope.event_id;
  revision.source_recognition_segment_id = recognition->segment_id;
  revision.source_recognition_revision = recognition->revision;
  revision.source_recognition_session_sequence =
      event.envelope.session_sequence;
  revision.source_recognition_surface_sequence =
      event.envelope.surface_sequence;
  revision.source_recognition_event_created_at_ns =
      event.envelope.event_created_at_ns;
  revision.backend_callback_trace_node_id =
      recognition->backend_callback_trace_node_id;
  revision.audio_start_frame = recognition->audio_start_frame;
  revision.audio_end_frame = recognition->audio_end_frame;
  revision.language = language_;

  if (recognition->is_final) {
    ResetActiveSegment();
  } else {
    ++next_caption_revision_;
  }
  LiveCaptionStabilizerUpdate update;
  update.status = LiveCaptionStabilizerStatus::kEmitted;
  update.revision = std::move(revision);
  return update;
}

void LiveCaptionStabilizer::ResetActiveSegment() {
  token_candidates_.clear();
  stable_text_.clear();
  last_emitted_text_.clear();
  active_segment_id_.reset();
  last_source_revision_ = 0;
  next_caption_revision_ = 1;
  max_stable_token_count_ = 0;
}

}  // namespace speech_harness
