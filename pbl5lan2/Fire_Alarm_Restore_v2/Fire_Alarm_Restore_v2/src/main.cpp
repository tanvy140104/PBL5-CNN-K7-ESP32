// Phiên bản rút gọn: giữ nguyên logic và chức năng, chỉ làm gọn trình bày để dễ đọc.

#include <Arduino.h>
#include <SPI.h>
#include <math.h>
#include <ctype.h>
#include <Adafruit_GFX.h>
#include <Adafruit_ILI9341.h>
#include <Adafruit_NeoPixel.h>
#include <DHT.h>
#include <ESP32Servo.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <esp_system.h>
#include "cnn_alarm_policy.h"

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "freertos/event_groups.h"
#include "freertos/timers.h"
#include "freertos/portable.h"

/* =========================
   Tùy chọn
   ========================= */
#define ENABLE_DEBUG_TASKS      1
#define ENABLE_STACK_DETAIL     0

#define STATE_MUTEX_TIMEOUT_MS  5
#define TFT_MUTEX_TIMEOUT_MS    10

/* =========================
   Chân cảm biến và ngõ ra
   ========================= */
#define FLAME_DO_PIN        27
#define FLAME_AO_PIN        34
#define MQ2_AO_PIN          32
#define DHT_PIN             4
#define DHT_TYPE            DHT11

#define BUZZER_PIN          25
#define PUMP_PIN            26

#define MANUAL_BTN_PIN      13
#define RESET_BTN_PIN       14

/* =========================
   WS2812 RGB
   ========================= */
#define RGB_WS2812_PIN      2
#define RGB_LED_COUNT       8

/* =========================
   Servo
   ========================= */
#define SERVO_PIN           15
#define SERVO_MIN_ANGLE     2
#define SERVO_MAX_ANGLE     178
#define SERVO_STEP_DEG      2
#define SERVO_STEP_DELAY_MS 35

/* =========================
   TFT ILI9341 SPI
   ========================= */
#define TFT_SCK             18
#define TFT_MISO            19
#define TFT_MOSI            23
#define TFT_RST             17
#define TFT_DC              16
#define TFT_BLK             33
#define TFT_CS              -1

/* =========================
   Logic và ngưỡng
   ========================= */
#define FLAME_ACTIVE_LEVEL  LOW
#define BUZZER_ACTIVE_LEVEL HIGH
#define PUMP_ACTIVE_LEVEL   LOW

#define TEMP_THRESHOLD_C      50.0f
#define MQ2_THRESHOLD         3000
#define HUMI_LOW_THRESHOLD    30.0f
#define FLAME_AO_THRESHOLD    2500

/* =========================
   Chu kỳ task
   ========================= */
#define SENSOR_PERIOD_MS      150
#define DHT_PERIOD_MS         2000
#define RGB_PERIOD_MS         30
#define TFT_PERIOD_MS         150
#define SERIAL_PERIOD_MS      2000
#define HEALTH_PERIOD_MS      5000

/* =========================
   Firebase / WiFi config
   ========================= */
// Tai khoan Firebase va Wi-Fi cua chu du an duoc khai bao rieng.
// KHONG dua file secrets.h da dien mat khau len GitHub hay gui cho nguoi khac.
#include "secrets.h"

// Firebase RTDB cua do an (khong them https:// va khong them dau / cuoi).
#define FIREBASE_HOST         "fire-alarm-system-b12bf-default-rtdb.asia-southeast1.firebasedatabase.app"
#define FIREBASE_PATH         "/sensor_logs/latest"
#define FIREBASE_UPLOAD_EVERY 5
#define FIREBASE_COMMAND_PATH "/commands"
#define FIREBASE_CNN_PATH     "/cnn_alarm/latest"
#define COMMAND_POLL_MS       500

/* =========================
   Event bit
   ========================= */
#define FIRE_DETECTED_BIT     (1 << 0)
#define GAS_DETECTED_BIT      (1 << 1)
#define TEMP_DETECTED_BIT     (1 << 2)
#define HUMI_LOW_BIT          (1 << 3)
#define FULL_ALARM_BIT        (1 << 4)
#define WARNING_ALARM_BIT     (1 << 5)
#define MANUAL_ALARM_BIT      (1 << 6)
#define RESET_HOLD_BIT        (1 << 7)

enum SystemMode
{
  MODE_SAFE = 0,
  MODE_WARNING,
  MODE_ALARM,
  MODE_MANUAL,
  MODE_RESET
};

/* =========================
   Dữ liệu cảm biến
   ========================= */
typedef struct
{
  int flameDO;
  int flameAO;
  int mq2AO;
  float tempC;
  float humi;
  bool dhtOk;
} SensorFrame_t;

/* =========================
   Trạng thái hệ thống
   ========================= */
typedef struct
{
  int flameDO;
  int flameAO;
  int mq2AO;
  float tempC;
  float humi;
  bool dhtOk;

  bool fire;
  bool gas;
  bool tempHigh;
  bool humiLow;

  bool manual;
  bool reset;
  bool buzzer;
  bool rgb;
  bool pump;

  int servoAngleValue;
  bool servoHold;
  int servoDirection;
  CnnAlarmFrame cnn;
} SystemState_t;

/* =========================
   RTOS objects
   ========================= */
EventGroupHandle_t systemEventGroup = NULL;
QueueHandle_t qSensor = NULL;
SemaphoreHandle_t mutexTFT = NULL;
SemaphoreHandle_t mutexState = NULL;
SemaphoreHandle_t semUiUpdate = NULL;
TimerHandle_t rgbBlinkTimer = NULL;
SemaphoreHandle_t mutexFirebaseHttp = NULL;

/* =========================
   Task handles
   ========================= */
TaskHandle_t hTaskReadSensors     = NULL;
TaskHandle_t hTaskProcessSensors  = NULL;
TaskHandle_t hTaskManualButton    = NULL;
TaskHandle_t hTaskResetButton     = NULL;
TaskHandle_t hTaskServoScan       = NULL;
TaskHandle_t hTaskAlarmControl    = NULL;
TaskHandle_t hTaskRgbStatus       = NULL;
TaskHandle_t hTaskDisplayTFT      = NULL;
TaskHandle_t hTaskSerialMonitor   = NULL;
TaskHandle_t hTaskHealthMonitor   = NULL;
TaskHandle_t hTaskFirebaseCommand = NULL;

/* =========================
   Hardware objects
   ========================= */
DHT dht(DHT_PIN, DHT_TYPE);
Servo flameServo;
Adafruit_ILI9341 tft(TFT_CS, TFT_DC, TFT_RST);
Adafruit_NeoPixel rgbStrip(RGB_LED_COUNT, RGB_WS2812_PIN, NEO_GRB + NEO_KHZ800);

/* =========================
   Shared state
   ========================= */
SystemState_t gState = {
  .flameDO = 1,
  .flameAO = 0,
  .mq2AO = 0,
  .tempC = 0.0f,
  .humi = 0.0f,
  .dhtOk = false,
  .fire = false,
  .gas = false,
  .tempHigh = false,
  .humiLow = false,
  .manual = false,
  .reset = false,
  .buzzer = false,
  .rgb = false,
  .pump = false,
  .servoAngleValue = SERVO_MIN_ANGLE,
  .servoHold = false,
  .servoDirection = 1,
  .cnn = {}
};

volatile bool rgbBlinkState = true;
volatile int  rgbModeApplied = -1;
volatile uint32_t serialPublishCounter = 0;
String lastProcessedCmdId = "";
String lastCommandStatus = "NONE";
String integrationBootId = "";
String lastCnnEventId = "";
uint32_t telemetrySequence = 0;
volatile bool cmdPumpOverrideEnabled = false;
volatile bool cmdPumpOverrideValue = false;
volatile bool cmdBuzzerOverrideEnabled = false;
volatile bool cmdBuzzerOverrideValue = false;

// Firebase Authentication ID token (thoi han ~1 gio). Chi truy cap khi da
// giu mutexFirebaseHttp, de hai FreeRTOS task khong dang nhap cung luc.
String firebaseIdToken = "";
uint32_t firebaseTokenExpiryMs = 0;
uint32_t firebaseLastLoginAttemptMs = 0;
bool firebaseHasTriedLogin = false;

/* =========================
   Cache TFT
   ========================= */
int   lastFlameState = -1;
int   lastFlameAO = -1;
int   lastGasAO = -1;
int   lastSystemMode = -1;
int   lastCnnDisplay = -1;
int   lastBuzzer = -1;
int   lastLed = -1;
int   lastPump = -1;
int   lastManualBtn = -1;
int   lastResetBtn = -1;
float lastTempC = -9999.0f;
float lastHumidity = -9999.0f;

/* =========================
   Màu TFT
   ========================= */
const uint16_t COLOR_BG        = 0x0841;
const uint16_t COLOR_HEADER    = 0x13A6;
const uint16_t COLOR_CARD      = 0x10A2;
const uint16_t COLOR_CARD2     = 0x18E3;
const uint16_t COLOR_BORDER    = 0x31C7;
const uint16_t COLOR_TEXT      = ILI9341_WHITE;
const uint16_t COLOR_LABEL     = 0x7D7C;
const uint16_t COLOR_SAFE_BG   = 0x05E0;
const uint16_t COLOR_WARN_BG   = 0xFD20;
const uint16_t COLOR_ALARM_BG  = 0xF940;
const uint16_t COLOR_MANUAL_BG = ILI9341_RED;
const uint16_t COLOR_RESET_BG  = ILI9341_BLUE;
const uint16_t COLOR_OFF_BG    = 0x5AEB;
const uint16_t COLOR_VALUE     = ILI9341_WHITE;

/* =========================================================
   Helper
   ========================================================= */
inline void lockState()
{
  if (mutexState) xSemaphoreTake(mutexState, portMAX_DELAY);
}

inline void unlockState()
{
  if (mutexState) xSemaphoreGive(mutexState);
}

inline bool lockStateTimed(TickType_t ticks)
{
  if (!mutexState) return false;
  return xSemaphoreTake(mutexState, ticks) == pdTRUE;
}

inline void requestUiUpdate()
{
  if (semUiUpdate) xSemaphoreGive(semUiUpdate);
}

bool copyState(SystemState_t *dst)
{
  if (!dst) return false;

  if (lockStateTimed(pdMS_TO_TICKS(STATE_MUTEX_TIMEOUT_MS))) {
    *dst = gState;
    unlockState();
    return true;
  }
  return false;
}

inline void setEventBit(EventBits_t bit, bool on)
{
  if (on) xEventGroupSetBits(systemEventGroup, bit);
  else    xEventGroupClearBits(systemEventGroup, bit);
}

SystemMode getSystemMode()
{
  EventBits_t bits = xEventGroupGetBits(systemEventGroup);

  if (bits & RESET_HOLD_BIT)   return MODE_RESET;
  if (bits & MANUAL_ALARM_BIT) return MODE_MANUAL;
  if (bits & FULL_ALARM_BIT)   return MODE_ALARM;
  if (bits & WARNING_ALARM_BIT) return MODE_WARNING;
  return MODE_SAFE;
}

String getModeString()
{
  switch (getSystemMode()) {
    case MODE_SAFE:    return "SAFE";
    case MODE_WARNING: return "WARNING";
    case MODE_ALARM:   return "ALARM";
    case MODE_MANUAL:  return "MANUAL";
    case MODE_RESET:   return "RESET";
    default:           return "SAFE";
  }
}

void updateAlarmBits()
{
  SystemState_t s;
  if (!copyState(&s)) return;

  bool fullAlarm = s.fire || s.gas || s.tempHigh;
  bool warning   = s.humiLow;

  setEventBit(FULL_ALARM_BIT, fullAlarm);
  setEventBit(WARNING_ALARM_BIT, warning);
}

void setBuzzer(bool on)
{
  digitalWrite(BUZZER_PIN, on ? BUZZER_ACTIVE_LEVEL : !BUZZER_ACTIVE_LEVEL);

  lockState();
  gState.buzzer = on;
  unlockState();

  requestUiUpdate();
}

void setPump(bool on)
{
  digitalWrite(PUMP_PIN, on ? PUMP_ACTIVE_LEVEL : !PUMP_ACTIVE_LEVEL);

  lockState();
  gState.pump = on;
  unlockState();

  requestUiUpdate();
}

void clearAllAlarmStates()
{
  lockState();
  gState.fire = false;
  gState.gas = false;
  gState.tempHigh = false;
  gState.humiLow = false;
  gState.manual = false;
  gState.buzzer = false;
  gState.pump = false;
  gState.rgb = false;
  gState.cnn = {};
  unlockState();

  xEventGroupClearBits(
    systemEventGroup,
    FIRE_DETECTED_BIT |
    GAS_DETECTED_BIT  |
    TEMP_DETECTED_BIT |
    HUMI_LOW_BIT      |
    FULL_ALARM_BIT    |
    WARNING_ALARM_BIT |
    MANUAL_ALARM_BIT
  );

  digitalWrite(BUZZER_PIN, !BUZZER_ACTIVE_LEVEL);
  digitalWrite(PUMP_PIN, !PUMP_ACTIVE_LEVEL);
}

bool ensureWiFiConnected(uint32_t timeoutMs)
{
  if (WiFi.status() == WL_CONNECTED) {
    return true;
  }

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  uint32_t startMs = millis();
  while (WiFi.status() != WL_CONNECTED && (millis() - startMs) < timeoutMs) {
    vTaskDelay(pdMS_TO_TICKS(300));
  }

  return WiFi.status() == WL_CONNECTED;
}

// Chuyen chuoi thanh gia tri JSON, ke ca khi mat khau chua ky tu dac biet.
String jsonQuote(const char *input)
{
  String result = "\"";
  for (const char *p = input; p && *p; ++p) {
    switch (*p) {
      case '\\': result += "\\\\"; break;
      case '"':  result += "\\\""; break;
      case '\n': result += "\\n"; break;
      case '\r': result += "\\r"; break;
      case '\t': result += "\\t"; break;
      default:   result += *p; break;
    }
  }
  return result + "\"";
}

String jsonGetString(const String &json, const char *key);

// PHAI goi khi da giu mutexFirebaseHttp.
// Dung Email/Password Firebase Authentication de lay ID token.
// Dang nhap lai truoc khi token het han.
bool ensureFirebaseAuthToken()
{
  uint32_t now = millis();
  if (firebaseIdToken.length() > 0 &&
      (int32_t)(now - firebaseTokenExpiryMs) < 0) {
    return true;
  }

  if (firebaseHasTriedLogin &&
      (uint32_t)(now - firebaseLastLoginAttemptMs) < 30000UL) {
    return false;
  }
  firebaseHasTriedLogin = true;
  firebaseLastLoginAttemptMs = now;
  firebaseIdToken = "";

  if (String(FIREBASE_API_KEY).length() < 10 ||
      String(FIREBASE_USER_EMAIL).indexOf('@') < 0 ||
      String(FIREBASE_USER_PASSWORD).length() < 6) {
    Serial.println("[Firebase Auth] Check include/secrets.h");
    return false;
  }

  WiFiClientSecure client;
  HTTPClient http;
  // Giu tuong thich firmware test_du16 goc; can cai thien TLS truoc khi
  // trien khai thuc te, vi setInsecure() bo qua chung chi may chu.
  client.setInsecure();
  String url = String("https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword?key=")
               + FIREBASE_API_KEY;
  if (!http.begin(client, url)) {
    Serial.println("[Firebase Auth] HTTP begin failed");
    return false;
  }

  http.setTimeout(6000);
  http.addHeader("Content-Type", "application/json");
  String payload = String("{\"email\":") + jsonQuote(FIREBASE_USER_EMAIL)
                 + ",\"password\":" + jsonQuote(FIREBASE_USER_PASSWORD)
                 + ",\"returnSecureToken\":true}";

  int httpCode = http.POST(payload);
  String response = httpCode == 200 ? http.getString() : "";
  http.end();

  if (httpCode != 200) {
    Serial.print("[Firebase Auth] Login failed, HTTP=");
    Serial.println(httpCode);
    return false;
  }

  String token = jsonGetString(response, "idToken");
  if (token.length() < 100) {
    Serial.println("[Firebase Auth] No ID token in response");
    return false;
  }

  firebaseIdToken = token;
  firebaseTokenExpiryMs = millis() + 55UL * 60UL * 1000UL;
  Serial.println("[Firebase Auth] Login OK");
  return true;
}

bool uploadToFirebaseLatest()
{
  if (!ensureWiFiConnected(5000)) {
    Serial.println("[Firebase] WiFi not connected.");
    return false;
  }

  SystemState_t s;
  if (!copyState(&s)) {
    Serial.println("[Firebase] State copy failed.");
    return false;
  }

  EventBits_t bits = xEventGroupGetBits(systemEventGroup);
  bool fullAlarmNow = (bits & FULL_ALARM_BIT) != 0;
  bool warningNow   = (bits & WARNING_ALARM_BIT) != 0;
  bool manualNow    = (bits & MANUAL_ALARM_BIT) != 0;
  bool resetNow     = (bits & RESET_HOLD_BIT) != 0;

  if (!mutexFirebaseHttp) {
    Serial.println("[Firebase] HTTP mutex missing.");
    return false;
  }

  if (xSemaphoreTake(mutexFirebaseHttp, pdMS_TO_TICKS(2000)) != pdTRUE) {
    Serial.println("[Firebase] HTTP mutex timeout.");
    return false;
  }

  if (!ensureFirebaseAuthToken()) {
    xSemaphoreGive(mutexFirebaseHttp);
    return false;
  }

  HTTPClient http;
  WiFiClientSecure client;
  String url = String("https://") + FIREBASE_HOST + FIREBASE_PATH + ".json?auth=" + firebaseIdToken;

  client.setInsecure();
  if (!http.begin(client, url)) {
    Serial.println("[Firebase] HTTP begin failed.");
    xSemaphoreGive(mutexFirebaseHttp);
    return false;
  }

  http.setTimeout(5000);
  http.addHeader("Content-Type", "application/json");

  unsigned long nowMs = millis();
  String payload = "{";
  payload += "\"mode\":\"" + getModeString() + "\",";
  payload += "\"updatedAt\":" + String(nowMs) + ",";
  payload += "\"integrationVersion\":2,";
  const bool cnnActive = cnnFrameActive(s.cnn, nowMs);
  payload += "\"cnnAlarmSupported\":true,";
  payload += "\"cnnActive\":" + String(cnnActive ? "true" : "false") + ",";
  payload += "\"cnnFire\":" + String(cnnActive && s.cnn.fire ? "true" : "false") + ",";
  payload += "\"cnnSmoke\":" + String(cnnActive && s.cnn.smoke ? "true" : "false") + ",";
  payload += "\"cnnNearFire\":" + String(cnnActive && s.cnn.nearFire ? "true" : "false") + ",";
  payload += "\"cnnFireAreaPermille\":" + String(cnnActive ? s.cnn.fireAreaPermille : 0) + ",";
  payload += "\"cnnEventId\":" + jsonQuote(lastCnnEventId.c_str()) + ",";
  payload += "\"bootId\":" + jsonQuote(integrationBootId.c_str()) + ",";
  payload += "\"sequence\":" + String(++telemetrySequence) + ",";
  payload += "\"lastSeen\":{\".sv\":\"timestamp\"},";
  payload += "\"lastCmdId\":" + jsonQuote(lastProcessedCmdId.c_str()) + ",";
  payload += "\"lastCmdStatus\":" + jsonQuote(lastCommandStatus.c_str()) + ",";
  payload += "\"millis\":" + String(nowMs) + ",";
  payload += "\"flameDO\":" + String(s.flameDO) + ",";
  payload += "\"flameAO\":" + String(s.flameAO) + ",";
  payload += "\"mq2AO\":" + String(s.mq2AO) + ",";
  payload += "\"tempC\":" + String(s.tempC, 1) + ",";
  payload += "\"humi\":" + String(s.humi, 1) + ",";
  payload += "\"dhtOk\":" + String(s.dhtOk ? "true" : "false") + ",";
  payload += "\"fire\":" + String(s.fire ? "true" : "false") + ",";
  payload += "\"gas\":" + String(s.gas ? "true" : "false") + ",";
  payload += "\"tempHigh\":" + String(s.tempHigh ? "true" : "false") + ",";
  payload += "\"humiLow\":" + String(s.humiLow ? "true" : "false") + ",";
  payload += "\"manual\":" + String(manualNow ? "true" : "false") + ",";
  payload += "\"reset\":" + String(resetNow ? "true" : "false") + ",";
  payload += "\"manualBtn\":" + String(manualNow ? "true" : "false") + ",";
  payload += "\"resetBtn\":" + String(resetNow ? "true" : "false") + ",";
  payload += "\"fullAlarm\":" + String(fullAlarmNow ? "true" : "false") + ",";
  payload += "\"warning\":" + String(warningNow ? "true" : "false") + ",";
  payload += "\"buzzer\":" + String(s.buzzer ? "true" : "false") + ",";
  payload += "\"rgb\":" + String(s.rgb ? "true" : "false") + ",";
  payload += "\"pump\":" + String(s.pump ? "true" : "false") + ",";
  payload += "\"servoAngle\":" + String(s.servoAngleValue);
  payload += "}";

  int httpCode = http.PUT(payload);
  bool ok = (httpCode >= 200 && httpCode < 300);
  if (!ok) {
    Serial.print("[Firebase] Upload fail, HTTP=");
    Serial.println(httpCode);
  }

  http.end();
  xSemaphoreGive(mutexFirebaseHttp);
  return ok;
}

bool jsonTryGetBool(const String &json, const char *key, bool *outValue)
{
  if (!outValue) return false;
  String pattern = String("\"") + key + "\"";
  int keyAt = json.indexOf(pattern);
  if (keyAt < 0) return false;
  int colon = json.indexOf(':', keyAt + pattern.length());
  if (colon < 0) return false;
  int start = colon + 1;
  while (start < (int)json.length() && isspace((unsigned char)json[start])) ++start;
  int end = start;
  while (end < (int)json.length() && !isspace((unsigned char)json[end]) && json[end] != ',' && json[end] != '}') ++end;
  const String token = json.substring(start, end);
  if (token == "true") {
    *outValue = true;
    return true;
  }
  if (token == "false") {
    *outValue = false;
    return true;
  }
  return false;
}

String jsonGetString(const String &json, const char *key)
{
  // Ho tro ca {"idToken":"..."} lan {"idToken": "..."}.
  String pattern = String("\"") + key + "\"";
  int keyAt = json.indexOf(pattern);
  if (keyAt < 0) return "";
  int colon = json.indexOf(':', keyAt + pattern.length());
  if (colon < 0) return "";
  int start = colon + 1;
  while (start < (int)json.length() &&
         (json[start] == ' ' || json[start] == '\n' || json[start] == '\r' || json[start] == '\t')) {
    ++start;
  }
  if (start >= (int)json.length() || json[start] != '"') return "";
  ++start;
  String value;
  for (int i = start; i < (int)json.length(); ++i) {
    char c = json[i];
    if (c == '"') return value;
    if (c == '\\' && i + 1 < (int)json.length()) {
      c = json[++i];
    }
    value += c;
  }
  return "";
}

bool jsonTryGetUint32(const String &json, const char *key, uint32_t *value)
{
  String pattern = String("\"") + key + "\"";
  int keyAt = json.indexOf(pattern);
  if (keyAt < 0 || !value) return false;
  int colon = json.indexOf(':', keyAt + pattern.length());
  if (colon < 0) return false;
  int start = colon + 1;
  while (start < (int)json.length() && isspace((unsigned char)json[start])) ++start;
  uint64_t number = 0;
  int end = start;
  while (end < (int)json.length() && json[end] >= '0' && json[end] <= '9') {
    number = number * 10 + (json[end++] - '0');
    if (number > UINT32_MAX) return false;
  }
  if (end == start) return false;
  while (end < (int)json.length() && isspace((unsigned char)json[end])) ++end;
  if (end >= (int)json.length() || (json[end] != ',' && json[end] != '}')) return false;
  *value = (uint32_t)number;
  return true;
}

void applyCnnAlarm(const String &payload)
{
  // Dedicated CNN channel. It never sets the pump or the native sensor alarm bits.
  const String eventId = jsonGetString(payload, "eventId");
  uint32_t schema = 0, area = 0;
  CnnAlarmFrame frame = {};
  if (eventId.length() == 0 || eventId.length() > 64 || eventId == lastCnnEventId ||
      jsonGetString(payload, "publisher") != "CNN_K7" ||
      jsonGetString(payload, "targetBootId") != integrationBootId ||
      !jsonTryGetUint32(payload, "schemaVersion", &schema) || schema != 1 ||
      !jsonTryGetUint32(payload, "expiresAtUptime", &frame.expiresAt) ||
      !jsonTryGetUint32(payload, "fireAreaPermille", &area) || area > 1000 ||
      !jsonTryGetBool(payload, "active", &frame.active) ||
      !jsonTryGetBool(payload, "fire", &frame.fire) ||
      !jsonTryGetBool(payload, "smoke", &frame.smoke) ||
      !jsonTryGetBool(payload, "nearFire", &frame.nearFire)) return;
  frame.fireAreaPermille = (uint16_t)area;
  if (!cnnFrameValid(frame, millis())) return;
  lockState();
  gState.cnn = frame;
  unlockState();
  lastCnnEventId = eventId;
  Serial.printf("[CNN] active=%d fire=%d smoke=%d near=%d area=%u/1000\n",
                frame.active, frame.fire, frame.smoke, frame.nearFire, frame.fireAreaPermille);
  requestUiUpdate();
}

void pollCnnAlarm()
{
  // Called only while mutexFirebaseHttp is held and Firebase auth is ready.
  HTTPClient http;
  WiFiClientSecure client;
  client.setInsecure();
  const String url = String("https://") + FIREBASE_HOST + FIREBASE_CNN_PATH + ".json?auth=" + firebaseIdToken;
  if (http.begin(client, url)) {
    http.setTimeout(2500);
    const int code = http.GET();
    if (code >= 200 && code < 300) applyCnnAlarm(http.getString());
    else Serial.printf("[CNN] GET failed HTTP=%d\n", code);
    http.end();
  }
}

void applyFirebaseCommand(const String &payload)
{
  String cmdId = jsonGetString(payload, "cmdId");
  if (cmdId.length() == 0 || cmdId == lastProcessedCmdId) {
    return;
  }

  // A retained command from before reboot, or a delayed network request, must not actuate outputs.
  // All web commands must target this boot and expire within 30 seconds of device uptime.
  uint32_t expiresAt = 0;
  if (jsonGetString(payload, "targetBootId") != integrationBootId ||
      !jsonTryGetUint32(payload, "expiresAtUptime", &expiresAt)) {
    return;
  }
  int32_t remaining = (int32_t)(expiresAt - millis());
  lastProcessedCmdId = cmdId;
  if (remaining <= 0 || remaining > 30000) {
    lastCommandStatus = "REJECTED_EXPIRED";
    return;
  }
  bool overrideValue = false;
  if ((jsonTryGetBool(payload, "pump", &overrideValue) ||
       jsonTryGetBool(payload, "buzzer", &overrideValue)) && getSystemMode() != MODE_SAFE) {
    lastCommandStatus = "REJECTED_MODE";
    return;
  }

  bool v = false;

  if (jsonTryGetBool(payload, "manualAlarm", &v)) {
    lockState();
    gState.manual = v;
    unlockState();
    setEventBit(MANUAL_ALARM_BIT, v);

    // Khi bật manual từ web, bỏ override riêng của pump/buzzer
    // để hệ thống quay về đúng logic MODE_MANUAL.
    if (v) {
      cmdPumpOverrideEnabled = false;
      cmdBuzzerOverrideEnabled = false;
    }
  }

  if (jsonTryGetBool(payload, "resetAlarm", &v) && v && hTaskResetButton) {
    xTaskNotifyGive(hTaskResetButton);
  }

  if (jsonTryGetBool(payload, "pump", &v)) {
    cmdPumpOverrideEnabled = true;
    cmdPumpOverrideValue = v;
  }

  if (jsonTryGetBool(payload, "buzzer", &v)) {
    cmdBuzzerOverrideEnabled = true;
    cmdBuzzerOverrideValue = v;
  }

  lastCommandStatus = "APPLIED"; // Accepted by firmware; telemetry still reports the actual output states.
  requestUiUpdate();
}

void performResetBlocking(TickType_t holdTicks)
{
  lockState();
  gState.reset = true;
  gState.servoHold = false;
  gState.servoAngleValue = SERVO_MIN_ANGLE;
  unlockState();

  xEventGroupSetBits(systemEventGroup, RESET_HOLD_BIT);
  requestUiUpdate();

  clearAllAlarmStates();
  xQueueReset(qSensor);
  flameServo.write(SERVO_MIN_ANGLE);

  vTaskDelay(holdTicks);

  lockState();
  gState.reset = false;
  unlockState();

  xEventGroupClearBits(systemEventGroup, RESET_HOLD_BIT);
  requestUiUpdate();
}

/* =========================================================
   RGB
   ========================================================= */
void setAllRgb(uint8_t r, uint8_t g, uint8_t b)
{
  for (int i = 0; i < RGB_LED_COUNT; i++) {
    rgbStrip.setPixelColor(i, rgbStrip.Color(r, g, b));
  }
  rgbStrip.show();
}

void clearRgb()
{
  rgbStrip.clear();
  rgbStrip.show();
}

void rgbBlinkTimerCallback(TimerHandle_t xTimer)
{
  (void)xTimer;
  rgbBlinkState = !rgbBlinkState;
}

void updateRgbStatus()
{
  SystemMode mode = getSystemMode();

  if ((int)mode != rgbModeApplied) {
    rgbModeApplied = (int)mode;
    rgbBlinkState = true;

    if (mode == MODE_MANUAL) {
      xTimerChangePeriod(rgbBlinkTimer, pdMS_TO_TICKS(120), 0);
    } else if (mode == MODE_WARNING) {
      xTimerChangePeriod(rgbBlinkTimer, pdMS_TO_TICKS(250), 0);
    } else {
      xTimerChangePeriod(rgbBlinkTimer, pdMS_TO_TICKS(300), 0);
    }
  }

  bool rgbOn = false;

  switch (mode)
  {
    case MODE_SAFE:
      setAllRgb(0, 120, 0);
      rgbOn = true;
      break;

    case MODE_WARNING:
      if (rgbBlinkState) {
        setAllRgb(255, 140, 0);
        rgbOn = true;
      } else {
        clearRgb();
        rgbOn = false;
      }
      break;

    case MODE_ALARM:
      if (rgbBlinkState) {
        setAllRgb(180, 0, 0);
        rgbOn = true;
      } else {
        clearRgb();
        rgbOn = false;
      }
      break;

    case MODE_MANUAL:
      if (rgbBlinkState) {
        setAllRgb(130, 0, 150);
        rgbOn = true;
      } else {
        clearRgb();
        rgbOn = false;
      }
      break;

    case MODE_RESET:
      setAllRgb(0, 0, 180);
      rgbOn = true;
      break;
  }

  lockState();
  gState.rgb = rgbOn;
  unlockState();
}

/* =========================================================
   TFT
   ========================================================= */
void drawPanel(int x, int y, int w, int h, const char *title)
{
  tft.fillRoundRect(x, y, w, h, 10, COLOR_CARD);
  tft.drawRoundRect(x, y, w, h, 10, COLOR_BORDER);

  tft.setTextColor(COLOR_LABEL);
  tft.setTextSize(1);
  tft.setCursor(x + 8, y + 6);
  tft.print(title);
}

void clearPanelValue(int x, int y, int w, int h)
{
  tft.fillRect(x, y, w, h, COLOR_CARD);
}

void drawOutputBox(int x, int y, int w, int h, const char *title, bool active, uint16_t activeColor)
{
  tft.fillRoundRect(x, y, w, h, 10, COLOR_CARD);
  tft.drawRoundRect(x, y, w, h, 10, COLOR_BORDER);

  tft.setTextColor(COLOR_LABEL);
  tft.setTextSize(1);
  tft.setCursor(x + 6, y + 5);
  tft.print(title);

  uint16_t boxColor = active ? activeColor : COLOR_OFF_BG;
  tft.fillRoundRect(x + 6, y + 18, w - 12, h - 24, 10, boxColor);

  tft.setTextColor(COLOR_TEXT);
  tft.setTextSize(2);

  const char *txt = active ? "ON" : "OFF";
  int16_t x1, y1;
  uint16_t tw, th;
  tft.getTextBounds((char*)txt, 0, 0, &x1, &y1, &tw, &th);
  tft.setCursor(x + (w - tw) / 2, y + 24);
  tft.print(txt);
}

void drawBigBadge(int mode)
{
  uint16_t badgeColor;
  const char *text;

  if (mode == MODE_RESET) {
    badgeColor = COLOR_RESET_BG;
    text = "RESET";
  } else if (mode == MODE_MANUAL) {
    badgeColor = COLOR_MANUAL_BG;
    text = "MANUAL";
  } else if (mode == MODE_ALARM) {
    badgeColor = COLOR_ALARM_BG;
    text = "ALARM";
  } else if (mode == MODE_WARNING) {
    badgeColor = COLOR_WARN_BG;
    text = "WARNING";
  } else if (mode == 100) {
    badgeColor = COLOR_ALARM_BG;
    text = "CNN FIRE";
  } else if (mode == 101) {
    badgeColor = COLOR_ALARM_BG;
    text = "CNN FIRE NEAR*";
  } else if (mode == 102) {
    badgeColor = COLOR_WARN_BG;
    text = "CNN SMOKE";
  } else {
    badgeColor = COLOR_SAFE_BG;
    text = "SAFE";
  }

  tft.fillRoundRect(10, 40, 300, 26, 12, badgeColor);
  tft.setTextColor(COLOR_TEXT);
  tft.setTextSize(2);

  int16_t x1, y1;
  uint16_t tw, th;
  tft.getTextBounds((char*)text, 0, 0, &x1, &y1, &tw, &th);
  tft.setCursor(10 + (300 - tw) / 2, 45);
  tft.print(text);
}

void drawStaticUI()
{
  tft.setRotation(1);
  tft.fillScreen(COLOR_BG);

  tft.fillRoundRect(10, 8, 300, 24, 10, COLOR_HEADER);
  tft.setTextColor(COLOR_TEXT);
  tft.setTextSize(1);
  tft.setCursor(14, 12);
  tft.print("SMART FIRE ALARM | CNN K7");

  tft.fillRoundRect(8, 38, 304, 30, 12, COLOR_CARD2);
  tft.drawRoundRect(8, 38, 304, 30, 12, COLOR_BORDER);

  drawPanel(8,   76, 148, 44, "FLAME");
  drawPanel(164, 76, 148, 44, "MQ2 GAS");
  drawPanel(8,  126, 148, 44, "TEMPERATURE");
  drawPanel(164,126, 148, 44, "HUMIDITY");

  drawOutputBox(8,   178, 58, 54, "BUZZ", false, COLOR_ALARM_BG);
  drawOutputBox(70,  178, 58, 54, "RGB",  false, COLOR_SAFE_BG);
  drawOutputBox(132, 178, 58, 54, "PUMP", false, COLOR_ALARM_BG);
  drawOutputBox(194, 178, 58, 54, "MAN",  false, COLOR_MANUAL_BG);
  drawOutputBox(256, 178, 58, 54, "RST",  false, COLOR_RESET_BG);
}

void updateTFT()
{
  SystemState_t s;
  if (!copyState(&s)) return;

  int systemMode = (int)getSystemMode();
  const bool cnnActive = cnnFrameActive(s.cnn, millis());
  if (systemMode == MODE_SAFE && cnnActive) {
    if (s.cnn.nearFire) systemMode = 101;
    else if (s.cnn.fire) systemMode = 100;
    else if (s.cnn.smoke) systemMode = 102;
  }
  const int cnnDisplay = cnnActive ? 10000 + (int)s.cnn.fire * 2000 + (int)s.cnn.smoke * 4000 +
                                   (int)s.cnn.nearFire * 8000 + s.cnn.fireAreaPermille : 0;
  if (cnnDisplay != lastCnnDisplay) {
    tft.fillRect(14, 22, 292, 9, COLOR_HEADER);
    tft.setTextSize(1);
    tft.setTextColor(!cnnActive ? COLOR_LABEL : s.cnn.fire ? COLOR_ALARM_BG : s.cnn.smoke ? COLOR_WARN_BG : COLOR_TEXT);
    tft.setCursor(14, 22);
    if (!cnnActive) tft.print("CNN: NO NEW FRAME");
    else {
      tft.print(s.cnn.fire ? "CNN:FIRE" : "CNN:");
      if (s.cnn.smoke) tft.print(s.cnn.fire ? "+SMOKE" : "SMOKE");
      if (!s.cnn.fire && !s.cnn.smoke) tft.print("NO FIRE/SMOKE");
      if (s.cnn.fire) {
        tft.print(" AREA:");
        tft.print(s.cnn.fireAreaPermille / 10.0f, 1);
        tft.print(s.cnn.nearFire ? "% *SIZE EST" : "%");
      }
    }
    lastCnnDisplay = cnnDisplay;
  }

  if (systemMode != lastSystemMode) {
    drawBigBadge(systemMode);
    lastSystemMode = systemMode;
  }

  if ((int)s.fire != lastFlameState || s.flameAO != lastFlameAO) {
    clearPanelValue(16, 92, 132, 20);

    tft.setTextSize(2);
    tft.setTextColor(s.fire ? COLOR_ALARM_BG : COLOR_SAFE_BG);
    tft.setCursor(16, 92);
    tft.print(s.fire ? "FIRE" : "SAFE");

    tft.setTextSize(1);
    tft.setTextColor(COLOR_TEXT);
    tft.setCursor(88, 98);
    tft.print("AO:");
    tft.print(s.flameAO);

    lastFlameState = s.fire;
    lastFlameAO = s.flameAO;
  }

  if (s.mq2AO != lastGasAO) {
    clearPanelValue(172, 92, 132, 20);

    tft.setTextSize(2);
    tft.setTextColor(s.gas ? COLOR_ALARM_BG : COLOR_VALUE);
    tft.setCursor(172, 92);
    tft.print(s.mq2AO);

    tft.setTextSize(1);
    tft.setTextColor(s.gas ? COLOR_ALARM_BG : COLOR_LABEL);
    tft.setCursor(248, 98);
    tft.print(s.gas ? "GAS!" : "NORMAL");

    lastGasAO = s.mq2AO;
  }

  if (fabs(s.tempC - lastTempC) >= 0.1f || !s.dhtOk) {
    clearPanelValue(16, 142, 132, 20);

    tft.setTextSize(2);
    if (s.dhtOk) {
      tft.setTextColor(s.tempHigh ? COLOR_ALARM_BG : COLOR_VALUE);
      tft.setCursor(16, 142);
      tft.print(s.tempC, 1);
      tft.print(" C");
    } else {
      tft.setTextColor(COLOR_LABEL);
      tft.setCursor(16, 142);
      tft.print("N/A");
    }

    lastTempC = s.tempC;
  }

  if (fabs(s.humi - lastHumidity) >= 0.1f || !s.dhtOk) {
    clearPanelValue(172, 142, 132, 20);

    tft.setTextSize(2);
    if (s.dhtOk) {
      tft.setTextColor(s.humiLow ? COLOR_ALARM_BG : COLOR_VALUE);
      tft.setCursor(172, 142);
      tft.print(s.humi, 1);
      tft.print(" %");

      if (s.humiLow) {
        tft.setTextSize(1);
        tft.setCursor(256, 148);
        tft.print("LOW!");
      }
    } else {
      tft.setTextColor(COLOR_LABEL);
      tft.setCursor(172, 142);
      tft.print("N/A");
    }

    lastHumidity = s.humi;
  }

  if ((int)s.buzzer != lastBuzzer) {
    drawOutputBox(8, 178, 58, 54, "BUZZ", s.buzzer, COLOR_ALARM_BG);
    lastBuzzer = s.buzzer;
  }

  if ((int)s.rgb != lastLed) {
    drawOutputBox(70, 178, 58, 54, "RGB", s.rgb, COLOR_SAFE_BG);
    lastLed = s.rgb;
  }

  if ((int)s.pump != lastPump) {
    drawOutputBox(132, 178, 58, 54, "PUMP", s.pump, COLOR_ALARM_BG);
    lastPump = s.pump;
  }

  if ((int)s.manual != lastManualBtn) {
    drawOutputBox(194, 178, 58, 54, "MAN", s.manual, COLOR_MANUAL_BG);
    lastManualBtn = s.manual;
  }

  if ((int)s.reset != lastResetBtn) {
    drawOutputBox(256, 178, 58, 54, "RST", s.reset, COLOR_RESET_BG);
    lastResetBtn = s.reset;
  }
}

/* =========================================================
   ISR nút nhấn
   ========================================================= */
void IRAM_ATTR isrManualButton()
{
  BaseType_t xHigherPriorityTaskWoken = pdFALSE;
  if (hTaskManualButton) vTaskNotifyGiveFromISR(hTaskManualButton, &xHigherPriorityTaskWoken);
  if (xHigherPriorityTaskWoken == pdTRUE) portYIELD_FROM_ISR();
}

void IRAM_ATTR isrResetButton()
{
  BaseType_t xHigherPriorityTaskWoken = pdFALSE;
  if (hTaskResetButton) vTaskNotifyGiveFromISR(hTaskResetButton, &xHigherPriorityTaskWoken);
  if (xHigherPriorityTaskWoken == pdTRUE) portYIELD_FROM_ISR();
}

/* =========================================================
   RTOS object
   ========================================================= */
bool createRtosObjects()
{
  qSensor = xQueueCreate(1, sizeof(SensorFrame_t));
  mutexTFT = xSemaphoreCreateMutex();
  mutexState = xSemaphoreCreateMutex();
  semUiUpdate = xSemaphoreCreateBinary();
  systemEventGroup = xEventGroupCreate();
  rgbBlinkTimer = xTimerCreate("RgbBlinkTimer", pdMS_TO_TICKS(300), pdTRUE, NULL, rgbBlinkTimerCallback);
  return qSensor && mutexTFT && mutexState && semUiUpdate && systemEventGroup && rgbBlinkTimer;
}

/* =========================================================
   TASK 1
   ========================================================= */
void TaskReadSensors(void *pvParameters)
{
  (void)pvParameters;
  SensorFrame_t frame;
  float lastTemp = 0.0f;
  float lastHumi = 0.0f;
  bool lastDhtOk = false;

  TickType_t lastWake = xTaskGetTickCount();
  TickType_t lastDhtTick = lastWake;

  while (1)
  {
    frame.flameDO = digitalRead(FLAME_DO_PIN);
    frame.flameAO = analogRead(FLAME_AO_PIN);
    frame.mq2AO   = analogRead(MQ2_AO_PIN);

    TickType_t nowTick = xTaskGetTickCount();
    if ((nowTick - lastDhtTick) >= pdMS_TO_TICKS(DHT_PERIOD_MS)) {
      float h = dht.readHumidity();
      float t = dht.readTemperature();

      if (!isnan(h) && !isnan(t)) {
        lastHumi = h;
        lastTemp = t;
        lastDhtOk = true;
      } else {
        lastDhtOk = false;
      }

      lastDhtTick = nowTick;
    }

    frame.tempC = lastTemp;
    frame.humi  = lastHumi;
    frame.dhtOk = lastDhtOk;

    xQueueOverwrite(qSensor, &frame);
    vTaskDelayUntil(&lastWake, pdMS_TO_TICKS(SENSOR_PERIOD_MS));
  }
}

/* =========================================================
   TASK 2
   ========================================================= */
void TaskProcessSensors(void *pvParameters)
{
  (void)pvParameters;
  SensorFrame_t frame;

  while (1)
  {
    if (xQueueReceive(qSensor, &frame, portMAX_DELAY) == pdPASS)
    {
      if (xEventGroupGetBits(systemEventGroup) & RESET_HOLD_BIT) continue;

      bool fireNow = (frame.flameDO == FLAME_ACTIVE_LEVEL) || (frame.flameAO <= FLAME_AO_THRESHOLD);
      bool gasNow  = (frame.mq2AO >= MQ2_THRESHOLD);
      bool tempNow = frame.dhtOk && (frame.tempC >= TEMP_THRESHOLD_C);
      bool humNow  = frame.dhtOk && (frame.humi < HUMI_LOW_THRESHOLD);

      lockState();
      gState.flameDO   = frame.flameDO;
      gState.flameAO   = frame.flameAO;
      gState.mq2AO     = frame.mq2AO;
      gState.tempC     = frame.tempC;
      gState.humi      = frame.humi;
      gState.dhtOk     = frame.dhtOk;
      gState.fire      = fireNow;
      gState.gas       = gasNow;
      gState.tempHigh  = tempNow;
      gState.humiLow   = humNow;
      unlockState();

      setEventBit(FIRE_DETECTED_BIT, fireNow);
      setEventBit(GAS_DETECTED_BIT, gasNow);
      setEventBit(TEMP_DETECTED_BIT, tempNow);
      setEventBit(HUMI_LOW_BIT, humNow);

      updateAlarmBits();
      requestUiUpdate();
    }
  }
}

/* =========================================================
   TASK 3
   ========================================================= */
void TaskManualButton(void *pvParameters)
{
  (void)pvParameters;
  TickType_t lastPressTick = 0;

  while (1)
  {
    if (ulTaskNotifyTake(pdTRUE, portMAX_DELAY) > 0)
    {
      TickType_t nowTick = xTaskGetTickCount();
      if ((nowTick - lastPressTick) < pdMS_TO_TICKS(200)) continue;
      lastPressTick = nowTick;

      lockState();
      gState.manual = !gState.manual;
      bool manualNow = gState.manual;
      unlockState();

      setEventBit(MANUAL_ALARM_BIT, manualNow);
      requestUiUpdate();
    }
  }
}

/* =========================================================
   TASK 4
   ========================================================= */
void TaskResetButton(void *pvParameters)
{
  (void)pvParameters;
  TickType_t lastPressTick = 0;

  while (1)
  {
    if (ulTaskNotifyTake(pdTRUE, portMAX_DELAY) > 0)
    {
      TickType_t nowTick = xTaskGetTickCount();
      if ((nowTick - lastPressTick) < pdMS_TO_TICKS(200)) continue;
      lastPressTick = nowTick;
      performResetBlocking(pdMS_TO_TICKS(5000));
    }
  }
}

/* =========================================================
   TASK 5
   ========================================================= */
void TaskServoScan(void *pvParameters)
{
  (void)pvParameters;
  const TickType_t delayTicks = pdMS_TO_TICKS(SERVO_STEP_DELAY_MS);

  flameServo.write(SERVO_MIN_ANGLE);

  lockState();
  gState.servoAngleValue = SERVO_MIN_ANGLE;
  gState.servoDirection = 1;
  gState.servoHold = false;
  unlockState();

  while (1)
  {
    bool resetNow = (xEventGroupGetBits(systemEventGroup) & RESET_HOLD_BIT) != 0;
    bool fireNow  = (xEventGroupGetBits(systemEventGroup) & FIRE_DETECTED_BIT) != 0;

    if (resetNow) {
      lockState();
      gState.servoAngleValue = SERVO_MIN_ANGLE;
      gState.servoHold = false;
      unlockState();

      flameServo.write(SERVO_MIN_ANGLE);
      vTaskDelay(pdMS_TO_TICKS(100));
      continue;
    }

    if (fireNow) {
      lockState();
      gState.servoHold = true;
      int holdAngle = gState.servoAngleValue;
      unlockState();

      flameServo.write(holdAngle);
      vTaskDelay(pdMS_TO_TICKS(80));
      continue;
    }

    int angle, dir;
    lockState();
    angle = gState.servoAngleValue;
    dir   = gState.servoDirection;
    unlockState();

    angle += dir * SERVO_STEP_DEG;
    if (angle >= SERVO_MAX_ANGLE) {
      angle = SERVO_MAX_ANGLE;
      dir = -1;
    } else if (angle <= SERVO_MIN_ANGLE) {
      angle = SERVO_MIN_ANGLE;
      dir = 1;
    }

    lockState();
    gState.servoAngleValue = angle;
    gState.servoDirection = dir;
    gState.servoHold = false;
    unlockState();

    flameServo.write(angle);
    vTaskDelay(delayTicks);
  }
}

/* =========================================================
   TASK 6
   ========================================================= */
void TaskAlarmControl(void *pvParameters)
{
  (void)pvParameters;

  while (1)
  {
    SystemMode mode = getSystemMode();
    SystemState_t snapshot;
    const bool copied = copyState(&snapshot);
    const bool cnnBuzzer = copied && cnnBuzzerRequested(snapshot.cnn, millis(), mode == MODE_RESET);
    if (copied && snapshot.cnn.active && !cnnFrameActive(snapshot.cnn, millis())) {
      lockState();
      // Do not clear a newer frame received after the snapshot.
      if (gState.cnn.expiresAt == snapshot.cnn.expiresAt) gState.cnn = {};
      unlockState();
      requestUiUpdate();
    }

    // Chỉ cho phép override từ web khi hệ thống đang SAFE.
    // Khi đã vào WARNING / ALARM / MANUAL / RESET thì ưu tiên logic hệ thống.
    if (mode == MODE_SAFE) {
      if (cmdPumpOverrideEnabled) {
        setPump(cmdPumpOverrideValue);
      } else {
        setPump(false);
      }

      if (cnnBuzzer) {
        setBuzzer(true);
      } else if (cmdBuzzerOverrideEnabled) {
        setBuzzer(cmdBuzzerOverrideValue);
      } else {
        setBuzzer(false);
      }

      vTaskDelay(pdMS_TO_TICKS(100));
      continue;
    }

    if (mode == MODE_RESET) {
      setBuzzer(false);
      setPump(false);
      vTaskDelay(pdMS_TO_TICKS(100));
    }
    else if (mode == MODE_MANUAL) {
      setBuzzer(true);
      setPump(true);
      vTaskDelay(pdMS_TO_TICKS(100));
    }
    else if (mode == MODE_ALARM) {
      setPump(true);
      setBuzzer(true);
      vTaskDelay(pdMS_TO_TICKS(250));
      setBuzzer(false);
      vTaskDelay(pdMS_TO_TICKS(150));
    }
    else if (mode == MODE_WARNING) {
      setPump(false);
      setBuzzer(true);
      vTaskDelay(pdMS_TO_TICKS(250));
      setBuzzer(false);
      vTaskDelay(pdMS_TO_TICKS(150));
    }
  }
}

/* =========================================================
   TASK 7
   ========================================================= */
void TaskRgbStatus(void *pvParameters)
{
  (void)pvParameters;
  TickType_t lastWake = xTaskGetTickCount();

  while (1)
  {
    updateRgbStatus();
    vTaskDelayUntil(&lastWake, pdMS_TO_TICKS(RGB_PERIOD_MS));
  }
}

/* =========================================================
   TASK 8
   ========================================================= */
void TaskDisplayTFT(void *pvParameters)
{
  (void)pvParameters;

  while (1)
  {
    if (semUiUpdate) {
      xSemaphoreTake(semUiUpdate, pdMS_TO_TICKS(TFT_PERIOD_MS));
    } else {
      vTaskDelay(pdMS_TO_TICKS(TFT_PERIOD_MS));
    }

    if (xSemaphoreTake(mutexTFT, pdMS_TO_TICKS(TFT_MUTEX_TIMEOUT_MS)) == pdTRUE) {
      updateTFT();
      xSemaphoreGive(mutexTFT);
    }
  }
}

/* =========================================================
   TASK 9
   ========================================================= */
void TaskSerialMonitor(void *pvParameters)
{
  (void)pvParameters;
  TickType_t lastWake = xTaskGetTickCount();

  while (1)
  {
    SystemState_t s;
    if (copyState(&s)) {
      Serial.print("Mode=");    Serial.print(getModeString());
      Serial.print(" Fire=");   Serial.print(s.fire);
      Serial.print(" Gas=");    Serial.print(s.gas);
      Serial.print(" Temp=");   Serial.print(s.tempC, 1);
      Serial.print(" Humi=");   Serial.print(s.humi, 1);
      Serial.print(" MQ2=");    Serial.print(s.mq2AO);
      Serial.print(" Buzzer="); Serial.print(s.buzzer);
      Serial.print(" Pump=");   Serial.print(s.pump);
      Serial.print(" RGB=");    Serial.print(s.rgb);
      Serial.print(" Manual="); Serial.print(s.manual);
      Serial.print(" Reset=");  Serial.print(s.reset);
      Serial.print(" Servo=");  Serial.print(s.servoAngleValue);
      const bool cnnActive = cnnFrameActive(s.cnn, millis());
      Serial.printf(" CNN=%d FireAI=%d SmokeAI=%d NearAI=%d AreaAI=%u\n", cnnActive,
                    cnnActive && s.cnn.fire, cnnActive && s.cnn.smoke,
                    cnnActive && s.cnn.nearFire, cnnActive ? s.cnn.fireAreaPermille : 0);

      serialPublishCounter++;
      if (serialPublishCounter >= FIREBASE_UPLOAD_EVERY) {
        (void)uploadToFirebaseLatest();
        serialPublishCounter = 0;
      }
    }

    vTaskDelayUntil(&lastWake, pdMS_TO_TICKS(SERIAL_PERIOD_MS));
  }
}

/* =========================================================
   TASK 10
   ========================================================= */
void TaskHealthMonitor(void *pvParameters)
{
  (void)pvParameters;
  TickType_t lastWake = xTaskGetTickCount();

  while (1)
  {
    Serial.println("===== RTOS HEALTH =====");
    Serial.print("FreeHeap    = "); Serial.println((uint32_t)xPortGetFreeHeapSize());
    Serial.print("MinEverHeap = "); Serial.println((uint32_t)xPortGetMinimumEverFreeHeapSize());
    Serial.print("NumTasks    = "); Serial.println((uint32_t)uxTaskGetNumberOfTasks());
    if (qSensor) {
      Serial.print("QueueFree   = "); Serial.println((uint32_t)uxQueueSpacesAvailable(qSensor));
    }
    Serial.println("=======================");
    vTaskDelayUntil(&lastWake, pdMS_TO_TICKS(HEALTH_PERIOD_MS));
  }
}

/* =========================================================
   TASK 11
   ========================================================= */
void TaskFirebaseCommand(void *pvParameters)
{
  (void)pvParameters;

  while (1)
  {
    if (!ensureWiFiConnected(3000)) {
      vTaskDelay(pdMS_TO_TICKS(COMMAND_POLL_MS));
      continue;
    }

    if (mutexFirebaseHttp && xSemaphoreTake(mutexFirebaseHttp, pdMS_TO_TICKS(2000)) == pdTRUE) {
      if (ensureFirebaseAuthToken()) {
        pollCnnAlarm();
        HTTPClient http;
        WiFiClientSecure client;
        String url = String("https://") + FIREBASE_HOST + FIREBASE_COMMAND_PATH + ".json?auth=" + firebaseIdToken;

        client.setInsecure();
        if (http.begin(client, url)) {
          http.setTimeout(4000);
          int httpCode = http.GET();

          if (httpCode >= 200 && httpCode < 300) {
            String payload = http.getString();
            if (payload.length() > 0 && payload != "null") {
              applyFirebaseCommand(payload);
            }
          } else {
            Serial.print("[Firebase] Command GET fail, HTTP=");
            Serial.println(httpCode);
          }

          http.end();
        }
      }

      xSemaphoreGive(mutexFirebaseHttp);
    }

    (void)uploadToFirebaseLatest();
    vTaskDelay(pdMS_TO_TICKS(COMMAND_POLL_MS));
  }
}

/* =========================================================
   setup
   ========================================================= */
void setup()
{
  Serial.begin(115200);
  integrationBootId = String(esp_random(), HEX) + "-" + String(esp_random(), HEX);

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  pinMode(FLAME_DO_PIN, INPUT);
  pinMode(FLAME_AO_PIN, INPUT);
  pinMode(MQ2_AO_PIN, INPUT);

  pinMode(MANUAL_BTN_PIN, INPUT_PULLUP);
  pinMode(RESET_BTN_PIN, INPUT_PULLUP);

  // Dat OFF truoc khi chuyen pin thanh OUTPUT; relay bom active LOW.
  digitalWrite(BUZZER_PIN, !BUZZER_ACTIVE_LEVEL);
  digitalWrite(PUMP_PIN, !PUMP_ACTIVE_LEVEL);
  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(PUMP_PIN, OUTPUT);

  analogReadResolution(12);
  dht.begin();

  if (!createRtosObjects()) {
    while (1) delay(1000);
  }

  if (!mutexFirebaseHttp) {
    mutexFirebaseHttp = xSemaphoreCreateMutex();
  }

  setBuzzer(false);
  setPump(false);

  flameServo.setPeriodHertz(50);
  flameServo.attach(SERVO_PIN, 500, 2500);
  flameServo.write(SERVO_MIN_ANGLE);

  rgbStrip.begin();
  rgbStrip.setBrightness(40);
  clearRgb();
  xTimerStart(rgbBlinkTimer, 0);

  pinMode(TFT_BLK, OUTPUT);
  digitalWrite(TFT_BLK, HIGH);

  SPI.begin(TFT_SCK, TFT_MISO, TFT_MOSI);
  tft.begin();

  if (xSemaphoreTake(mutexTFT, pdMS_TO_TICKS(TFT_MUTEX_TIMEOUT_MS)) == pdTRUE) {
    drawStaticUI();
    updateTFT();
    xSemaphoreGive(mutexTFT);
  }

  requestUiUpdate();

  xTaskCreatePinnedToCore(TaskReadSensors,     "ReadSensors",  4096, NULL, 2, &hTaskReadSensors,     1);
  xTaskCreatePinnedToCore(TaskProcessSensors,  "ProcessSensors", 4096, NULL, 2, &hTaskProcessSensors, 1);
  xTaskCreatePinnedToCore(TaskManualButton,    "ManualBtn",    2048, NULL, 3, &hTaskManualButton,    1);
  xTaskCreatePinnedToCore(TaskResetButton,     "ResetBtn",     2048, NULL, 3, &hTaskResetButton,     1);
  xTaskCreatePinnedToCore(TaskServoScan,       "ServoScan",    3072, NULL, 1, &hTaskServoScan,       0);
  xTaskCreatePinnedToCore(TaskAlarmControl,    "AlarmCtrl",    3072, NULL, 2, &hTaskAlarmControl,    1);
  xTaskCreatePinnedToCore(TaskRgbStatus,       "RgbStatus",    2048, NULL, 1, &hTaskRgbStatus,       0);
  xTaskCreatePinnedToCore(TaskDisplayTFT,      "DisplayTFT",   4096, NULL, 1, &hTaskDisplayTFT,      0);
  xTaskCreatePinnedToCore(TaskFirebaseCommand, "FirebaseCmd",  8192, NULL, 1, &hTaskFirebaseCommand, 0);

#if ENABLE_DEBUG_TASKS
  xTaskCreatePinnedToCore(TaskSerialMonitor,   "SerialMon",    8192, NULL, 1, &hTaskSerialMonitor,   0);
  xTaskCreatePinnedToCore(TaskHealthMonitor,   "HealthMon",    3072, NULL, 1, &hTaskHealthMonitor,   0);
#endif

 attachInterrupt(digitalPinToInterrupt(MANUAL_BTN_PIN), isrManualButton, FALLING);
  attachInterrupt(digitalPinToInterrupt(RESET_BTN_PIN), isrResetButton, FALLING);

  Serial.println("Smart Fire Alarm RTOS start.");
}

/* =========================================================
   loop
   ========================================================= */
void loop()
{
  vTaskDelay(pdMS_TO_TICKS(1000));
}
