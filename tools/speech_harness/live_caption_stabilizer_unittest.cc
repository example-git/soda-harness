#include "tools/speech_harness/live_caption_stabilizer.h"

#include <iostream>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace speech_harness {
namespace {

#define TEST_CHECK(condition)                                                \
  do {                                                                       \
    if (!(condition)) {                                                      \
      std::cerr << __func__ << ":" << __LINE__ << ": check failed: "       \
                << #condition << std::endl;                                  \
      return false;                                                          \
    }                                                                        \
  } while (false)

CanonicalEvent RecognitionEvent(EventId event_id,
                                SegmentId segment_id,
                                uint64_t revision,
                                bool is_final,
                                std::string text) {
  CanonicalEvent event;
  event.envelope.event_id = event_id;
  event.envelope.session_id = 11;
  event.envelope.surface_id = 22;
  event.envelope.session_sequence = event_id + 10;
  event.envelope.surface_sequence = event_id;
  event.envelope.event_created_at_ns = 1000 + event_id;
  event.envelope.trace_graph_id = 2000 + event_id;
  event.envelope.attribution_status = AttributionStatus::kComplete;
  event.envelope.source_ranges.push_back(
      {1, 0, event_id, 0, event_id, std::nullopt, std::nullopt, std::nullopt});
  event.envelope.kind = CanonicalEventKind::kRecognitionUpdate;
  RecognitionUpdate update;
  update.segment_id = segment_id;
  update.revision = revision;
  update.is_final = is_final;
  update.hypotheses.push_back({std::move(text), 0.9f});
  update.hypotheses.push_back({"ignored alternative", std::nullopt});
  update.audio_start_frame = 0;
  update.audio_end_frame = event_id;
  update.backend_callback_trace_node_id = 3000 + event_id;
  event.payload = std::move(update);
  return event;
}

CanonicalEvent LanguageEvent(
    EventId event_id,
    std::string language,
    LanguageApplicationStatus application_status =
        LanguageApplicationStatus::kApplied) {
  CanonicalEvent event;
  event.envelope.event_id = event_id;
  event.envelope.kind = CanonicalEventKind::kLanguageUpdate;
  LanguageUpdate update;
  update.language = std::move(language);
  update.application_status = application_status;
  event.payload = std::move(update);
  return event;
}

CanonicalEvent BoundaryEvent(EventId event_id,
                             SegmentId segment_id,
                             uint64_t revision) {
  CanonicalEvent event;
  event.envelope.event_id = event_id;
  event.envelope.kind = CanonicalEventKind::kSegmentBoundary;
  SegmentBoundary boundary;
  boundary.segment_id = segment_id;
  boundary.last_revision = revision;
  boundary.next_session_frame = event_id;
  event.payload = boundary;
  return event;
}

bool GreedyPartialsEmitChangedFullRevisionsAndFinalAlwaysEmits() {
  LiveCaptionStabilizer stabilizer({2, 16 * 1024, 4096});
  TEST_CHECK(stabilizer.configuration_validation().ok());

  LiveCaptionStabilizerUpdate update =
      stabilizer.Apply(RecognitionEvent(1, 7, 1, false, "hello world"));
  TEST_CHECK(update.status == LiveCaptionStabilizerStatus::kUnchanged);

  update =
      stabilizer.Apply(RecognitionEvent(2, 7, 2, false, "hello world"));
  TEST_CHECK(update.status == LiveCaptionStabilizerStatus::kEmitted);
  TEST_CHECK(update.revision->text == "hello world");
  TEST_CHECK(update.revision->stabilized_prefix_token_count == 3);
  TEST_CHECK(!update.revision->is_final);
  TEST_CHECK(update.revision->revision == 1);

  update =
      stabilizer.Apply(RecognitionEvent(3, 7, 3, false, "hello there"));
  TEST_CHECK(update.status == LiveCaptionStabilizerStatus::kUnchanged);
  update =
      stabilizer.Apply(RecognitionEvent(4, 7, 4, false, "hello there"));
  TEST_CHECK(update.status == LiveCaptionStabilizerStatus::kEmitted);
  TEST_CHECK(update.revision->text == "hello there");
  TEST_CHECK(update.revision->stabilized_prefix_token_count == 3);
  TEST_CHECK(update.revision->revision == 2);

  update = stabilizer.Apply(RecognitionEvent(5, 7, 5, true, "hello there"));
  TEST_CHECK(update.status == LiveCaptionStabilizerStatus::kEmitted);
  TEST_CHECK(update.revision->text == "hello there");
  TEST_CHECK(update.revision->is_final);
  TEST_CHECK(!update.revision->stabilized_prefix_token_count.has_value());
  TEST_CHECK(update.revision->revision == 3);
  TEST_CHECK(!stabilizer.active_segment_id().has_value());
  return true;
}

bool FinalBypassesFrequencyAndPreservesSourceMetadata() {
  LiveCaptionStabilizer stabilizer({50, 1024, 256});
  TEST_CHECK(stabilizer.Apply(LanguageEvent(1, "en-US")).status ==
             LiveCaptionStabilizerStatus::kIgnored);
  TEST_CHECK(stabilizer
                 .Apply(LanguageEvent(
                     2, "hi-IN", LanguageApplicationStatus::kNotRequested))
                 .status == LiveCaptionStabilizerStatus::kIgnored);
  LiveCaptionStabilizerUpdate update =
      stabilizer.Apply(RecognitionEvent(3, 9, 8, true, "immediate final"));
  TEST_CHECK(update.status == LiveCaptionStabilizerStatus::kEmitted);
  const CaptionRevision& revision = *update.revision;
  TEST_CHECK(revision.caption_segment_id == 9);
  TEST_CHECK(revision.revision == 1);
  TEST_CHECK(revision.source_recognition_event_id == 3);
  TEST_CHECK(revision.source_recognition_segment_id == 9);
  TEST_CHECK(revision.source_recognition_revision == 8);
  TEST_CHECK(revision.source_recognition_session_sequence == 13);
  TEST_CHECK(revision.source_recognition_surface_sequence == 3);
  TEST_CHECK(revision.source_recognition_event_created_at_ns == 1003);
  TEST_CHECK(revision.backend_callback_trace_node_id == 3003);
  TEST_CHECK(revision.audio_start_frame == 0);
  TEST_CHECK(revision.audio_end_frame == 3);
  TEST_CHECK(revision.language == "en-US");
  TEST_CHECK(revision.is_final);
  return true;
}

bool Utf8ByteAndScalarLimitsFailClosedWithoutTruncation() {
  LiveCaptionStabilizer scalar_limited({0, 32, 2});
  LiveCaptionStabilizerUpdate valid = scalar_limited.Apply(
      RecognitionEvent(1, 1, 1, false, "\xC3\xA9\xF0\x9F\x98\x8A"));
  TEST_CHECK(valid.status == LiveCaptionStabilizerStatus::kEmitted);
  TEST_CHECK(valid.revision->text == "\xC3\xA9\xF0\x9F\x98\x8A");
  LiveCaptionStabilizerUpdate overflow = scalar_limited.Apply(
      RecognitionEvent(2, 1, 2, false, "\xC3\xA9\xF0\x9F\x98\x8A" "a"));
  TEST_CHECK(overflow.status == LiveCaptionStabilizerStatus::kSegmentLimit);
  TEST_CHECK(overflow.error.has_value());
  TEST_CHECK(overflow.error->scope == ErrorScope::kCaption);
  TEST_CHECK(overflow.error->code == ErrorCode::kCaptionSegmentLimit);
  TEST_CHECK(overflow.error->terminates_surface);
  TEST_CHECK(overflow.error->source_ranges.size() == 1);
  TEST_CHECK(overflow.error->source_ranges[0].source_epoch == 1);
  TEST_CHECK(!overflow.revision);
  TEST_CHECK(scalar_limited.failed());

  LiveCaptionStabilizer byte_limited({0, 5, 8});
  overflow = byte_limited.Apply(
      RecognitionEvent(1, 2, 1, true, "\xC3\xA9\xF0\x9F\x98\x8A"));
  TEST_CHECK(overflow.status == LiveCaptionStabilizerStatus::kSegmentLimit);
  return true;
}

bool SourceBoundaryUsesLastEmittedCaptionRevision() {
  LiveCaptionStabilizer stabilizer({0, 1024, 256});
  TEST_CHECK(stabilizer.Apply(RecognitionEvent(1, 4, 7, false, "before"))
                 .status == LiveCaptionStabilizerStatus::kEmitted);
  LiveCaptionStabilizerUpdate boundary =
      stabilizer.Apply(BoundaryEvent(2, 4, 7));
  TEST_CHECK(boundary.status == LiveCaptionStabilizerStatus::kBoundaryApplied);
  TEST_CHECK(boundary.boundary.has_value());
  TEST_CHECK(boundary.boundary->segment_id == 4);
  TEST_CHECK(boundary.boundary->last_revision == 1);
  TEST_CHECK(boundary.boundary->next_session_frame == 2);
  TEST_CHECK(!stabilizer.active_segment_id().has_value());

  LiveCaptionStabilizerUpdate after =
      stabilizer.Apply(RecognitionEvent(3, 3, 1, false, "after"));
  TEST_CHECK(after.status == LiveCaptionStabilizerStatus::kEmitted);
  TEST_CHECK(after.revision->caption_segment_id == 3);
  TEST_CHECK(after.revision->revision == 1);
  return true;
}

bool SourceBoundaryIsSuppressedWithoutPublishedCaption() {
  LiveCaptionStabilizer stabilizer({2, 1024, 256});
  TEST_CHECK(stabilizer.Apply(RecognitionEvent(1, 4, 1, false, "pending"))
                 .status == LiveCaptionStabilizerStatus::kUnchanged);
  LiveCaptionStabilizerUpdate boundary =
      stabilizer.Apply(BoundaryEvent(2, 4, 1));
  TEST_CHECK(boundary.status == LiveCaptionStabilizerStatus::kBoundaryApplied);
  TEST_CHECK(!boundary.boundary.has_value());
  TEST_CHECK(!stabilizer.active_segment_id().has_value());
  return true;
}

bool DisplayFormattingNormalizesSpacingCapitalizationAndFinalPunctuation() {
  LiveCaptionStabilizerOptions options;
  options.min_token_frequency = 0;
  options.max_utf8_bytes = 1024;
  options.max_unicode_scalars = 256;
  options.display_format.normalize_spacing = true;
  options.display_format.capitalize_sentences = true;
  options.display_format.append_period_to_final = true;
  LiveCaptionStabilizer stabilizer(options);

  LiveCaptionStabilizerUpdate interim = stabilizer.Apply(
      RecognitionEvent(1, 8, 1, false, "  hello   ,   world  "));
  TEST_CHECK(interim.status == LiveCaptionStabilizerStatus::kEmitted);
  TEST_CHECK(interim.revision->text == "Hello, world");
  TEST_CHECK(!interim.revision->is_final);

  LiveCaptionStabilizerUpdate final = stabilizer.Apply(
      RecognitionEvent(2, 8, 2, true, "hello. this is a test\""));
  TEST_CHECK(final.status == LiveCaptionStabilizerStatus::kEmitted);
  TEST_CHECK(final.revision->text == "Hello. This is a test.\"");
  TEST_CHECK(final.revision->is_final);

  LiveCaptionStabilizerOptions limited_options = options;
  limited_options.max_utf8_bytes = 5;
  limited_options.max_unicode_scalars = 5;
  LiveCaptionStabilizer limited(limited_options);
  LiveCaptionStabilizerUpdate overflow =
      limited.Apply(RecognitionEvent(3, 9, 1, true, "hello"));
  TEST_CHECK(overflow.status == LiveCaptionStabilizerStatus::kSegmentLimit);
  TEST_CHECK(overflow.error.has_value());
  TEST_CHECK(overflow.error->code == ErrorCode::kCaptionSegmentLimit);
  return true;
}

bool EnglishFormattingHandlesUnicodeQuotesAndLanguageChanges() {
  CaptionDisplayFormatOptions display_format;
  display_format.normalize_spacing = true;
  display_format.capitalize_sentences = true;
  display_format.append_period_to_final = true;

  std::string formatted;
  TEST_CHECK(FormatCaptionDisplayText("“hello”", true, display_format, 1024,
                                      256, &formatted)
                 .ok());
  TEST_CHECK(formatted == "“Hello.”");
  TEST_CHECK(FormatCaptionDisplayText("hello…”", true, display_format, 1024,
                                      256, &formatted)
                 .ok());
  TEST_CHECK(formatted == "Hello…”");

  LiveCaptionStabilizerOptions options;
  options.min_token_frequency = 0;
  options.max_utf8_bytes = 1024;
  options.max_unicode_scalars = 256;
  options.display_format = display_format;
  LiveCaptionStabilizer stabilizer(options);
  TEST_CHECK(stabilizer.Apply(LanguageEvent(1, "fr-FR")).status ==
             LiveCaptionStabilizerStatus::kIgnored);
  LiveCaptionStabilizerUpdate french = stabilizer.Apply(
      RecognitionEvent(2, 9, 1, true, "bonjour ; tout le monde"));
  TEST_CHECK(french.status == LiveCaptionStabilizerStatus::kEmitted);
  TEST_CHECK(french.revision->text == "bonjour ; tout le monde");
  return true;
}

bool ValidationAndOutOfOrderInputsAreAtomic() {
  CaptionTextSurfaceOptions options;
  TEST_CHECK(!ValidateCaptionTextSurfaceOptions(options).ok());
  options.surface_id = 1;
  options.output_queue = {4, 4096};
  TEST_CHECK(ValidateCaptionTextSurfaceOptions(options).ok());
  options.stabilizer.max_utf8_bytes = 0;
  TEST_CHECK(!ValidateCaptionTextSurfaceOptions(options).ok());

  LiveCaptionStabilizer stabilizer({0, 1024, 256});
  TEST_CHECK(stabilizer.Apply(RecognitionEvent(1, 1, 2, false, "valid"))
                 .status == LiveCaptionStabilizerStatus::kEmitted);
  LiveCaptionStabilizerUpdate invalid =
      stabilizer.Apply(RecognitionEvent(2, 1, 2, false, "duplicate"));
  TEST_CHECK(invalid.status == LiveCaptionStabilizerStatus::kInvalid);
  TEST_CHECK(!stabilizer.failed());
  invalid = stabilizer.Apply(RecognitionEvent(3, 2, 1, false, "other"));
  TEST_CHECK(invalid.status == LiveCaptionStabilizerStatus::kInvalid);
  TEST_CHECK(stabilizer.active_segment_id() == 1);
  return true;
}

using TestFunction = bool (*)();
struct TestCase {
  std::string_view name;
  TestFunction function;
};

int RunTests() {
  const TestCase tests[] = {
      {"GreedyPartialsEmitChangedFullRevisionsAndFinalAlwaysEmits",
       &GreedyPartialsEmitChangedFullRevisionsAndFinalAlwaysEmits},
      {"FinalBypassesFrequencyAndPreservesSourceMetadata",
       &FinalBypassesFrequencyAndPreservesSourceMetadata},
      {"Utf8ByteAndScalarLimitsFailClosedWithoutTruncation",
       &Utf8ByteAndScalarLimitsFailClosedWithoutTruncation},
      {"SourceBoundaryUsesLastEmittedCaptionRevision",
       &SourceBoundaryUsesLastEmittedCaptionRevision},
      {"SourceBoundaryIsSuppressedWithoutPublishedCaption",
       &SourceBoundaryIsSuppressedWithoutPublishedCaption},
      {"DisplayFormattingNormalizesSpacingCapitalizationAndFinalPunctuation",
       &DisplayFormattingNormalizesSpacingCapitalizationAndFinalPunctuation},
      {"EnglishFormattingHandlesUnicodeQuotesAndLanguageChanges",
       &EnglishFormattingHandlesUnicodeQuotesAndLanguageChanges},
      {"ValidationAndOutOfOrderInputsAreAtomic",
       &ValidationAndOutOfOrderInputsAreAtomic},
  };
  int failures = 0;
  for (const TestCase& test : tests) {
    if (!test.function()) {
      std::cerr << "FAILED: " << test.name << std::endl;
      ++failures;
    }
  }
  if (failures == 0) {
    std::cout << "Passed " << std::size(tests)
              << " Live Caption stabilizer tests." << std::endl;
  }
  return failures == 0 ? 0 : 1;
}

}  // namespace
}  // namespace speech_harness

int main() {
  return speech_harness::RunTests();
}
