"""The PC held awake while requests run (serve/awake.py): once, from its own thread, and let go after the last."""
import threading
import time
import unittest

from serve.awake import Awake


class Holds(unittest.TestCase):
    def setUp(self):
        self.calls, self.threads = [], set()

    def hold(self, on):
        self.calls.append(on)
        self.threads.add(threading.get_ident())

    def until(self, calls):
        end = time.monotonic() + 5
        while self.calls != calls and time.monotonic() < end:
            time.sleep(0.005)
        self.assertEqual(self.calls, calls)

    def test_once_for_requests_together_and_from_one_thread(self):
        a = Awake(self.hold, linger_s=0.05)
        with a.answering():
            with a.answering():
                self.until([True])
            time.sleep(0.1)
            self.assertEqual(self.calls, [True])              # one still runs
        self.until([True, False])
        with a.answering():
            self.until([True, False, True])
        self.until([True, False, True, False])
        self.assertEqual(len(self.threads), 1)
        self.assertNotIn(threading.get_ident(), self.threads)

    def test_the_next_step_comes_before_it_lets_go(self):
        a = Awake(self.hold, linger_s=60)
        for _ in range(3):
            with a.answering():
                self.until([True])
        time.sleep(0.05)
        self.assertEqual(self.calls, [True])

    def test_turned_off_and_on_while_it_answers(self):
        a = Awake(self.hold, on=False, linger_s=0.05)
        with a.answering():
            time.sleep(0.05)
            self.assertEqual(self.calls, [])
            a.set(True)
            self.until([True])
            a.set(False)
            self.until([True, False])

    def test_an_answer_that_fails_lets_go_too(self):
        a = Awake(self.hold, linger_s=0)
        with self.assertRaises(ValueError):
            with a.answering():
                self.until([True])
                raise ValueError
        self.until([True, False])

    def test_nothing_where_the_system_has_no_such_thing(self):
        a = Awake(None)
        with a.answering():
            self.assertIsNone(a._thread)
        self.assertFalse(a.supported)


if __name__ == "__main__":
    unittest.main()
