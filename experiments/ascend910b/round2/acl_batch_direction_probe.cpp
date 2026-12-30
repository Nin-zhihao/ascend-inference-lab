#include <acl/acl.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <initializer_list>

static void check(aclError code) {
    if (code != ACL_SUCCESS) {
        std::fprintf(stderr, "setup/verification failed with ACL code %d\n", code);
        std::exit(2);
    }
}

int main() {
    constexpr size_t row_bytes = 4096;
    constexpr size_t allocation_bytes = 4 * row_bytes;
    check(aclInit(nullptr));
    check(aclrtSetDevice(0));
    aclrtStream stream;
    check(aclrtCreateStream(&stream));
    void *device_source, *device_target, *pinned_source, *readback;
    check(aclrtMalloc(&device_source, allocation_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    check(aclrtMalloc(&device_target, allocation_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    check(aclrtMallocHost(&pinned_source, allocation_bytes));
    check(aclrtMallocHost(&readback, allocation_bytes));
    for (size_t row = 0; row < 4; ++row) {
        std::memset(static_cast<char*>(pinned_source) + row * row_bytes, 41 + row, row_bytes);
    }
    check(aclrtMemcpy(device_source, allocation_bytes, pinned_source, allocation_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    for (bool v2 : {false, true}) {
        for (bool d2d : {true, false}) {
            check(aclrtMemset(device_target, allocation_bytes, 0, allocation_bytes));
            void* source = d2d ? device_source : pinned_source;
            void* sources[]{static_cast<char*>(source) + 2 * row_bytes, source};
            void* destinations[]{device_target, static_cast<char*>(device_target) + 2 * row_bytes};
            size_t sizes[]{row_bytes, row_bytes}, limits[]{row_bytes, row_bytes};
            size_t attrs_index = 0, fail_index = std::numeric_limits<size_t>::max();
            aclrtMemcpyBatchAttr attrs{};
            attrs.dstLoc = {0, ACL_MEM_LOCATION_TYPE_DEVICE};
            attrs.srcLoc = {0, d2d ? ACL_MEM_LOCATION_TYPE_DEVICE : ACL_MEM_LOCATION_TYPE_HOST};
            const aclError status = v2
                ? aclrtMemcpyBatchAsyncV2(destinations, limits, sources, sizes, 2, &attrs, &attrs_index, 1, stream)
                : aclrtMemcpyBatchAsync(destinations, limits, sources, sizes, 2, &attrs, &attrs_index, 1, &fail_index, stream);
            const aclError sync = aclrtSynchronizeStream(stream);
            check(aclrtMemcpy(readback, allocation_bytes, device_target, allocation_bytes, ACL_MEMCPY_DEVICE_TO_HOST));
            bool match = true;
            for (size_t byte = 0; byte < allocation_bytes; ++byte) {
                const size_t row = byte / row_bytes;
                const unsigned char expected = row == 0 ? 43 : row == 2 ? 41 : 0;
                if (static_cast<unsigned char*>(readback)[byte] != expected) {
                    match = false;
                    break;
                }
            }
            std::printf("api=%s kind=%s submit=%d sync=%d fail_index=%zu byte_match=%d\n",
                        v2 ? "BatchAsyncV2" : "BatchAsync", d2d ? "D2D" : "pinned-H2D",
                        status, sync, fail_index, match);
        }
    }
    check(aclrtFreeHost(pinned_source));
    check(aclrtFreeHost(readback));
    check(aclrtFree(device_source));
    check(aclrtFree(device_target));
    check(aclrtDestroyStream(stream));
    check(aclrtResetDevice(0));
    check(aclFinalize());
}

