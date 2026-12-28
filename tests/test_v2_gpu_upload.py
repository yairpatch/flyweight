"""flyweight_gpu_upload_sync must not return before the bytes are on the device."""
import ctypes
import unittest

from flyweight.v2 import V2Model, _library


class UploadSyncTests(unittest.TestCase):
    def test_other_streams_see_the_upload(self):
        """CUDA's synchronous copy returns with a small pageable upload still
        queued on the default stream, which the runtimes' streams do not wait
        for: before the fix about 2% of these read back the previous bytes on
        an idle GPU, and more on a busy one."""
        if not V2Model.gpu_info()["available"]:
            self.skipTest("native CUDA runtime is unavailable")
        library = _library()
        u64, pointer = ctypes.c_uint64, ctypes.c_void_p

        def call(name, types, *arguments):
            function = getattr(library, "flyweight_gpu_" + name)
            function.argtypes, function.restype = types, ctypes.c_int
            self.assertEqual(function(*arguments), 0, name)

        call("init", [ctypes.c_int32], 0)
        size = 4096
        device, stream, host = u64(), u64(), pointer()
        call("alloc", [u64, ctypes.POINTER(u64)], size, ctypes.byref(device))
        self.addCleanup(call, "free", [u64], device)
        call("host_alloc", [u64, ctypes.POINTER(pointer)], size, ctypes.byref(host))
        self.addCleanup(call, "host_free", [pointer], host)
        call("stream_create", [ctypes.POINTER(u64)], ctypes.byref(stream))
        self.addCleanup(call, "stream_destroy", [u64], stream)
        stale = 0
        for attempt in range(4000):
            source = bytes([attempt % 250 + 1]) * size
            call("upload_sync", [u64, pointer, u64], device, source, size)
            call("download", [pointer, u64, u64, u64], host, device, size, stream)
            call("stream_sync", [u64], stream)
            stale += ctypes.string_at(host, size) != source
        self.assertEqual(stale, 0)


if __name__ == "__main__":
    unittest.main()
