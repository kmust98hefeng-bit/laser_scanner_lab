"""Offline frame-validation checks. Never opens a serial port."""
import unittest
from p100s_readback import validate_reply
from turntable_modbus_identify import crc16, read_request


def frame(body):
    return body + crc16(body).to_bytes(2, "little")


class ReplyTests(unittest.TestCase):
    def setUp(self):
        self.request = read_request(1, 71, 3)
        self.reply = bytes.fromhex("0103060001006000001cab")

    def test_real_capture(self):
        self.assertEqual(validate_reply(self.request, self.reply), [1, 96, 0])

    def test_local_echo_followed_by_reply(self):
        self.assertEqual(validate_reply(self.request, self.request + self.reply), [1, 96, 0])

    def test_bad_crc(self):
        with self.assertRaises(ValueError):
            validate_reply(self.request, self.reply[:-1] + b"\x00")

    def test_wrong_slave_with_valid_crc(self):
        with self.assertRaises(ValueError):
            validate_reply(self.request, frame(b"\x02" + self.reply[1:-2]))

    def test_wrong_count_with_valid_crc(self):
        with self.assertRaises(ValueError):
            validate_reply(self.request, frame(bytes.fromhex("0103020001")))

    def test_extra_bytes_with_valid_crc(self):
        with self.assertRaises(ValueError):
            validate_reply(self.request, frame(self.reply[:-2] + b"\x00"))

    def test_wrong_function_with_valid_crc(self):
        with self.assertRaises(ValueError):
            validate_reply(self.request, frame(b"\x01\x04" + self.reply[2:-2]))

    def test_exception(self):
        with self.assertRaisesRegex(ValueError, "exception 2"):
            validate_reply(self.request, frame(bytes.fromhex("018302")))

    def test_no_reply_or_echo_only(self):
        for reply in (b"", self.request):
            with self.subTest(reply=reply), self.assertRaises(ValueError):
                validate_reply(self.request, reply)


if __name__ == "__main__":
    unittest.main()
