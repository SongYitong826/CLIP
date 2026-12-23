#pragma once

#include <string>
#include <vector>

// Keep the hierarchical builders and the optimized reader on the same cache keys.
inline constexpr int kHivfLeafBins = 20;
inline constexpr int kHivfHierarchyBins = 5;

inline std::vector<int> clip_benchmark_nprobes(
    const std::string& dataset_name,
    int nlist) {
  if (dataset_name == "sift1m") {
    return {5, 8, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 150, 180, 200, 300, 400};
  }
  if (dataset_name == "deep1m") {
    return {5, 8, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 150, 180, 200, 300, 400, 500, 600, 700};
  }
  if (dataset_name == "glove1.2m") {
    return {40, 60, 80, 100, 120, 150, 180, 200, 250, 300, 350, 400, 450, 500, 550, 650};
  }
  if (dataset_name == "tiny5m") {
    return {30, 40, 60, 80, 100, 120, 150, 180, 200, 250, 300, 350, 400, 450};
  }
  if (dataset_name == "msong") {
    return {5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 20, 25, 30, 35, 40, 45, 50, 60};
  }
  if (dataset_name == "gist") {
    return {40,  60,  80,  100, 120, 150, 180, 200, 250, 300,
            400, 500, 600, 700, 800, 900, 1000, 1200, 1500, 2000};
  }
  if (dataset_name == "openai1536") {
    return {40, 60, 80, 100, 120, 150, 180, 200, 250, 300, 400, 500, 600, 700, 800};
  }

  // Preserve a usable fallback for datasets not listed above.
  if (nlist <= 2000) {
    return {5, 8, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 150, 200};
  }
  return {40, 60, 80, 100, 120, 150, 180, 200, 250, 300, 400, 500, 600, 700, 800};
}
