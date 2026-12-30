"""Meaningful protocol regressions for the archived flight replay schema."""
import unittest

from g1_suite import protocol


class ProtocolTests(unittest.TestCase):
    def test_positive_and_negative(self):
        self.assertTrue(protocol('{"detected":true,"label":"火焰","bbox":[1,2,900,999]}')['pass'])
        self.assertTrue(protocol('{"detected":false,"label":"火焰","bbox":null}')['pass'])

    def test_boolean_and_bounds_are_strict(self):
        for text in ['{"detected":1,"label":"火焰","bbox":[1,2,900,999]}',
                     '{"detected":true,"label":"火焰","bbox":[true,2,900,999]}',
                     '{"detected":true,"label":"火焰","bbox":[1,2,0,999]}',
                     '{"detected":false,"label":"火焰","bbox":[1,2,3,4]}',
                     '[]','null','```json\n{}\n```']:
            with self.subTest(text=text):self.assertFalse(protocol(text)['pass'])


if __name__=='__main__':unittest.main()
