#pragma once
#include <stdint.h>

// Bounding-box area heuristic, NOT a measured distance in metres.
static const uint16_t CNN_NEAR_AREA_PERMILLE = 150;
static const int32_t CNN_MAX_LEASE_MS = 15000;

struct CnnAlarmFrame {
  bool active;
  bool fire;
  bool smoke;
  bool nearFire;
  uint16_t fireAreaPermille;
  uint32_t expiresAt;
};

inline bool cnnLeaseValid(uint32_t expiresAt, uint32_t now) {
  const int32_t remaining = static_cast<int32_t>(expiresAt - now);
  return remaining > 0 && remaining <= CNN_MAX_LEASE_MS;
}

inline bool cnnFrameValid(const CnnAlarmFrame &frame, uint32_t now) {
  return cnnLeaseValid(frame.expiresAt, now) && frame.fireAreaPermille <= 1000 &&
    (!frame.nearFire || (frame.fire && frame.fireAreaPermille >= CNN_NEAR_AREA_PERMILLE)) &&
    (frame.fire || frame.fireAreaPermille == 0) &&
    (frame.active || (!frame.fire && !frame.smoke && !frame.nearFire));
}

inline bool cnnFrameActive(const CnnAlarmFrame &frame, uint32_t now) {
  return frame.active && cnnFrameValid(frame, now);
}

inline bool cnnBuzzerRequested(const CnnAlarmFrame &frame, uint32_t now, bool reset) {
  return !reset && cnnFrameActive(frame, now) && frame.nearFire;
}
