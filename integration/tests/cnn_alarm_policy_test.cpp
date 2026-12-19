// Native firmware policy tests: no hardware or actuator access.
#include <assert.h>
#include "cnn_alarm_policy.h"

int main() {
  CnnAlarmFrame fire = {true, true, false, true, 250, 11000};
  assert(cnnBuzzerRequested(fire, 1000, false));
  assert(!cnnBuzzerRequested(fire, 1000, true));  // Reset always wins.
  assert(!cnnBuzzerRequested(fire, 11000, false));  // Expired, even if GET repeats the same frame.
  fire.fireAreaPermille = 149;
  assert(!cnnFrameValid(fire, 1000));
  fire.fireAreaPermille = 150;
  assert(cnnFrameValid(fire, 1000));
  fire.fire = false;
  assert(!cnnFrameValid(fire, 1000));
  CnnAlarmFrame smoke = {true, false, true, false, 0, 11000};
  assert(cnnFrameActive(smoke, 1000));
  assert(!cnnBuzzerRequested(smoke, 1000, false));
  CnnAlarmFrame small = {true, true, false, false, 20, 11000};
  assert(cnnFrameActive(small, 1000));
  assert(!cnnBuzzerRequested(small, 1000, false));
  CnnAlarmFrame stop = {false, false, false, false, 0, 11000};
  assert(cnnFrameValid(stop, 1000));
  assert(!cnnFrameActive(stop, 1000));
  assert(!cnnLeaseValid(1000 + CNN_MAX_LEASE_MS + 1, 1000));
  const uint32_t beforeWrap = UINT32_MAX - 999;
  fire = {true, true, false, true, 250, 9000};
  assert(cnnBuzzerRequested(fire, beforeWrap, false));
  assert(!cnnBuzzerRequested(fire, 9000, false));
  assert(!cnnLeaseValid(UINT32_MAX - 10, 100));
  return 0;
}
