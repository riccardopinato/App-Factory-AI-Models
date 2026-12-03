import struct
import unittest
from scripts.tflite_elf_16k_audit import inspect_arm64_elf,REQUIRED_ALIGNMENT,MAVEN_URL
def fake_arm64(alignment,offset=0,vaddr=0):
    data=bytearray(160)
    data[:6]=b"\x7fELF\x02\x01"
    struct.pack_into("<H",data,18,183)
    struct.pack_into("<Q",data,32,64)
    struct.pack_into("<H",data,54,56)
    struct.pack_into("<H",data,56,1)
    struct.pack_into("<I",data,64,1)
    struct.pack_into("<Q",data,72,offset)
    struct.pack_into("<Q",data,80,vaddr)
    struct.pack_into("<Q",data,112,alignment)
    return bytes(data)
class NativeAlignTests(unittest.TestCase):
    def test_pinned_source_registry(self):
        from scripts.tflite_elf_16k_audit import ACTUAL_RELOCATED_COORD,REQUESTED_GRADLE_COORD
        self.assertEqual(ACTUAL_RELOCATED_COORD,"com.google.ai.edge.litert:litert:1.0.1")
        self.assertEqual(REQUESTED_GRADLE_COORD,"org.tensorflow:tensorflow-lite:2.17.0")

    def test_16k_aligned(self):
        self.assertTrue(inspect_arm64_elf(fake_arm64(REQUIRED_ALIGNMENT))[0]["16k_eligible"])
    def test_4k_blocked(self):
        self.assertFalse(inspect_arm64_elf(fake_arm64(4096))[0]["16k_eligible"])
    def test_alignment_congruence_blocked(self):
        self.assertFalse(inspect_arm64_elf(fake_arm64(16384,4096,0))[0]["16k_eligible"])
    def test_wrong_architecture_blocked(self):
        b=bytearray(fake_arm64(16384))
        struct.pack_into("<H",b,18,62)
        with self.assertRaises(ValueError):
            inspect_arm64_elf(bytes(b))
    def test_source_pinned_version(self):
        self.assertTrue(MAVEN_URL.endswith("/litert/1.0.1/litert-1.0.1.aar"))
