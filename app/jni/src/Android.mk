LOCAL_PATH := $(call my-dir)

include $(CLEAR_VARS)
LOCAL_MODULE := main
SDL_PATH := ../SDL
LOCAL_C_INCLUDES := $(LOCAL_PATH)/$(SDL_PATH)/include
LOCAL_SRC_FILES := skyforge.cpp
LOCAL_SHARED_LIBRARIES := SDL2
LOCAL_LDLIBS := -lGLESv2 -llog
LOCAL_CPPFLAGS := -std=c++17 -O3 -fno-math-errno -fno-trapping-math
LOCAL_CFLAGS := -O3
include $(BUILD_SHARED_LIBRARY)
