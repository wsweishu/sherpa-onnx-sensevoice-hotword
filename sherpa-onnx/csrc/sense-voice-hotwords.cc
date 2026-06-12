// sherpa-onnx/csrc/sense-voice-hotwords.cc
//
// Copyright (c) 2026

#include "sherpa-onnx/csrc/sense-voice-hotwords.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {
namespace {

constexpr int32_t kMaxSegmentationsPerPhrase = 4;

void Trim(std::string *s) {
  const char *whitespace = " \t\r\n";
  size_t begin = s->find_first_not_of(whitespace);
  if (begin == std::string::npos) {
    s->clear();
    return;
  }
  size_t end = s->find_last_not_of(whitespace);
  *s = s->substr(begin, end - begin + 1);
}

bool ParseFloat(const std::string &s, float *value) {
  if (s.empty()) return false;
  char *end = nullptr;
  errno = 0;
  float parsed = std::strtof(s.c_str(), &end);
  if (errno != 0 || end == s.c_str() || *end != '\0') return false;
  *value = parsed;
  return true;
}

bool ParseLine(const std::string &input, std::string *phrase, float *weight) {
  std::string line = input;
  Trim(&line);
  if (line.empty() || line[0] == '#') return false;

  *weight = 1.0f;
  size_t split = line.find_last_of(" \t");
  if (split != std::string::npos) {
    std::string tail = line.substr(split + 1);
    std::string candidate = tail;
    if (!candidate.empty() && candidate[0] == ':') {
      candidate.erase(candidate.begin());
    }
    float parsed = 0;
    if (ParseFloat(candidate, &parsed)) {
      *weight = parsed;
      line.erase(split);
      Trim(&line);
    }
  }

  if (line.empty()) return false;
  *phrase = std::move(line);
  return true;
}

std::string AsciiLower(const std::string &s) {
  std::string ans = s;
  std::transform(ans.begin(), ans.end(), ans.begin(), [](unsigned char c) {
    return c < 128 ? static_cast<char>(std::tolower(c))
                   : static_cast<char>(c);
  });
  return ans;
}

struct Piece {
  std::string text;
  int32_t id;
};

struct Segmentation {
  float quality = 0;
  std::vector<int32_t> ids;
};

void KeepBest(std::vector<Segmentation> *items) {
  std::sort(items->begin(), items->end(),
            [](const Segmentation &a, const Segmentation &b) {
              if (a.quality != b.quality) return a.quality > b.quality;
              return a.ids.size() < b.ids.size();
            });
  if (items->size() > kMaxSegmentationsPerPhrase) {
    items->resize(kMaxSegmentationsPerPhrase);
  }
}

std::vector<std::vector<int32_t>> Segment(
    const std::string &text,
    const std::map<unsigned char, std::vector<Piece>> &pieces) {
  std::vector<std::vector<Segmentation>> paths(text.size() + 1);
  paths[0].push_back(Segmentation{});

  for (size_t pos = 0; pos < text.size(); ++pos) {
    if (paths[pos].empty()) continue;
    auto piece_it = pieces.find(static_cast<unsigned char>(text[pos]));
    if (piece_it == pieces.end()) continue;

    for (const Piece &piece : piece_it->second) {
      if (piece.text.size() > text.size() - pos ||
          text.compare(pos, piece.text.size(), piece.text) != 0) {
        continue;
      }

      size_t next_pos = pos + piece.text.size();
      for (const Segmentation &path : paths[pos]) {
        Segmentation next = path;
        next.ids.push_back(piece.id);
        float len = static_cast<float>(piece.text.size());
        next.quality += len * len;
        paths[next_pos].push_back(std::move(next));
      }
      KeepBest(&paths[next_pos]);
    }
  }

  std::vector<std::vector<int32_t>> ans;
  for (auto &path : paths[text.size()]) {
    ans.push_back(std::move(path.ids));
  }
  return ans;
}

}  // namespace

bool EncodeSenseVoiceHotwords(
    std::istream &is, const SymbolTable &symbol_table, int32_t blank_id,
    float base_score, std::vector<std::vector<int32_t>> *token_ids,
    std::vector<float> *scores) {
  token_ids->clear();
  scores->clear();

  std::map<unsigned char, std::vector<Piece>> pieces;
  for (int32_t id = 0; id != symbol_table.NumSymbols(); ++id) {
    if (id == blank_id || !symbol_table.Contains(id)) continue;
    std::string piece = symbol_table[id];
    if (piece.empty() || piece[0] == '<') continue;
    pieces[static_cast<unsigned char>(piece[0])].push_back(
        Piece{std::move(piece), id});
  }

  std::string line;
  bool ok = true;
  std::set<std::vector<int32_t>> unique;
  while (std::getline(is, line)) {
    std::string phrase;
    float weight = 1.0f;
    if (!ParseLine(line, &phrase, &weight)) continue;

    std::vector<std::string> spellings = {phrase};
    std::string lowercase = AsciiLower(phrase);
    if (lowercase != phrase) {
      spellings.push_back(std::move(lowercase));
    }

    std::vector<std::string> variants;
    for (const std::string &spelling : spellings) {
      variants.push_back(spelling);
      if (!spelling.empty() && spelling[0] != ' ') {
        variants.push_back(" " + spelling);
      }
    }

    int32_t before = static_cast<int32_t>(token_ids->size());
    for (const std::string &variant : variants) {
      for (auto &ids : Segment(variant, pieces)) {
        if (ids.empty() || !unique.insert(ids).second) continue;
        token_ids->push_back(std::move(ids));
        scores->push_back(base_score * weight);
      }
    }

    if (static_cast<int32_t>(token_ids->size()) == before) {
      SHERPA_ONNX_LOGE("Cannot tokenize SenseVoice hotword: '%s'",
                       phrase.c_str());
      ok = false;
    }
  }

  return ok;
}

}  // namespace sherpa_onnx
