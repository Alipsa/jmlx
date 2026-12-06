"""Offline integration checks for the selected-dependency report.

Run: python3 scripts/tests/test_check_dependencies.py
Requires Python 3.9+ and zsh (macOS, or any host with zsh installed).
These checks run in macOS CI and remain independent of ordinary Gradle builds.
"""

import os
import re
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[2]


class DependencyReportTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in (
            "scripts/checkDependencies.zsh",
            "scripts/bootstrap-native.sh",
            "settings.gradle",
            "buildSrc/build.gradle",
            "gradle/libs.versions.toml",
            "gradle/wrapper/gradle-wrapper.properties",
        ):
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO / name, target)
        # Only the catalog's quoted versions and inline Spotless pin are needed;
        # keep the fixture reader compatible with macOS system Python 3.9.
        catalog = (self.root / "gradle/libs.versions.toml").read_text()
        versions = re.search(r"(?ms)^\[versions\]\s*$(.*?)(?=^\[|\Z)", catalog)[1]
        self.pins = dict(re.findall(r'^([\w-]+)\s*=\s*"([^"]+)"', versions, re.M))
        plugins = re.search(r"(?ms)^\[plugins\]\s*$(.*?)(?=^\[|\Z)", catalog)[1]
        self.pins["spotless"] = re.search(
            r'^spotless\s*=.*?[,{]\s*version\s*=\s*"([^"]+)"', plugins, re.M)[1]
        self.bin = self.root / "bin"
        self.bin.mkdir()
        # Every network endpoint is replaced. Matching the pinned wheel avoids
        # native tag resolution; a git stub fails if unexpectedly called.
        native = (self.root / "scripts/bootstrap-native.sh").read_text()
        wheel = native.split('MLX_METAL_VERSION="')[1].split('"')[0]
        (self.bin / "curl").write_text(
            "#!/bin/sh\ncase \"$*\" in\n"
            "*pypi.org*) printf '%s' '{\"version\":\"" + wheel + "\"}';;\n"
            "*services.gradle.org*) printf '%s' '{\"version\":\"1.0\"}';;\n"
            '*maven-metadata.xml*) cat "$TEST_METADATA";;\n'
            "*) exit 95;;\nesac\n"
        )
        (self.bin / "git").write_text("#!/bin/sh\nexit 96\n")
        for stub in self.bin.iterdir():
            stub.chmod(0o755)
        self.metadata = self.root / "metadata.xml"
        self.set_metadata("99.0.0-M1", ["1.0", "98.0.0", "99.0.0-M1"])

    def set_metadata(self, release, versions, tag="release"):
        self.metadata.write_text(
            f"<metadata><versioning><{tag}>{release}</{tag}><versions>"
            + "".join(f"<version>{v}</version>" for v in versions)
            + "</versions></versioning></metadata>"
        )

    def edit(self, name, old, new):
        path = self.root / name
        text = path.read_text()
        self.assertIn(old, text)
        path.write_text(text.replace(old, new))

    def run_report(self):
        result = subprocess.run(
            ["zsh", str(self.root / "scripts/checkDependencies.zsh")],
            env={**os.environ, "PATH": f"{self.bin}:{os.environ['PATH']}",
                 "TEST_METADATA": str(self.metadata)},
            text=True, capture_output=True, check=True,
        )
        self.assertNotIn("awk:", result.stderr)
        self.assertNotIn("sed:", result.stderr)
        return result.stdout + result.stderr

    def test_stable_pins_ignore_prereleases_and_match_build_src(self):
        output = self.run_report()
        self.assertNotIn("WARNING:", output)
        self.assertIn("-> 98.0.0 available", output)
        self.assertNotIn("99.0.0-M1 available", output)
        self.assertIn("(all pins match the catalog)", output)

    def test_prerelease_pin_can_receive_prerelease_update(self):
        self.edit("gradle/libs.versions.toml", f'junit-jupiter = "{self.pins["junit-jupiter"]}"',
                  'junit-jupiter = "6.2.0-M1"')
        output = self.run_report()
        self.assertIn("junit-jupiter-api: 6.2.0-M1 -> 99.0.0-M1 available", output)
        self.assertIn(f'buildSrc JUnit: {self.pins["junit-jupiter"]} differs from catalog 6.2.0-M1', output)

    def test_each_duplicated_pin_warns_on_drift(self):
        for key in ("spotless", "checkstyle", "google-java-format", "junit-jupiter"):
            pin = self.pins[key]
            path = self.root / "buildSrc/build.gradle"
            original = path.read_text()
            path.write_text(original.replace(pin, "0.0.1"))
            output = self.run_report()
            self.assertIn(f"0.0.1 differs from catalog {pin}", output)
            path.write_text(original)

    def test_sections_do_not_depend_on_file_order(self):
        path = self.root / "gradle/libs.versions.toml"
        original = path.read_text()
        versions, rest = original.split("[versions]\n", 1)[1].split("[libraries]\n", 1)
        libraries, plugins = rest.split("[plugins]\n", 1)
        path.write_text(
            '[libraries]\ncheckstyle = { module = "wrong:checkstyle" }\n'
            'junit-jupiter = { module = "wrong:junit" }\n'
            'spotless = { version = "0.0.1" }\n' + libraries
            + '[plugins]\n' + plugins + '[versions]\n' + versions
        )
        output = self.run_report()
        self.assertNotIn("WARNING:", output)
        self.assertNotIn("wrong:", output)
        self.assertIn("(all pins match the catalog)", output)

    def test_catalog_keys_are_matched_literally(self):
        self.edit("scripts/checkDependencies.zsh", "catalog_version junit-jupiter",
                  "catalog_version junit.jupiter+")
        self.edit("gradle/libs.versions.toml", "junit-jupiter =",
                  'junitXjupiterr = "0.0.1"\njunit.jupiter+ =')
        output = self.run_report()
        self.assertIn(f'junit-jupiter-api: {self.pins["junit-jupiter"]} ->', output)
        self.assertNotIn("WARNING:", output)

    def test_build_src_junit_coordinate_is_matched_literally(self):
        self.edit("buildSrc/build.gradle", "dependencies {",
                  "dependencies {\n    testImplementation platform('orgXjunit:junit-bom:0.0.1')")
        self.assertNotIn("WARNING:", self.run_report())

    def test_missing_and_unsupported_declarations_warn(self):
        self.edit("gradle/libs.versions.toml", f'checkstyle = "{self.pins["checkstyle"]}"', '# missing')
        self.edit("gradle/libs.versions.toml", f'version = "{self.pins["spotless"]}"',
                  'version.ref = "spotless"')
        output = self.run_report()
        self.assertIn("com.puppycrawl.tools:checkstyle: could not parse", output)
        self.assertIn("com.diffplug.spotless: could not parse", output)
        self.assertNotIn("buildSrc Checkstyle:", output)
        self.assertNotIn("buildSrc Spotless:", output)
        self.edit("buildSrc/build.gradle", f"googleJavaFormat('{self.pins['google-java-format']}')", "googleJavaFormat()")
        self.assertIn("buildSrc google-java-format: could not parse", self.run_report())

    def test_prerelease_pin_receives_final_of_same_base(self):
        path = self.root / "gradle/libs.versions.toml"
        original = path.read_text()
        for suffix in ("M1", "RC1", "alpha1", "beta1", "SNAPSHOT"):
            with self.subTest(suffix=suffix):
                path.write_text(original.replace(
                    f'junit-jupiter = "{self.pins["junit-jupiter"]}"',
                    f'junit-jupiter = "6.2.0-{suffix}"'))
                self.set_metadata("6.2.0", ["6.2.0-M1", "6.2.0"])
                self.assertIn(f"junit-jupiter-api: 6.2.0-{suffix} -> 6.2.0 available",
                              self.run_report())

    def test_equivalent_numeric_bases_and_stable_aliases(self):
        path = self.root / "gradle/libs.versions.toml"
        original = path.read_text()
        cases = (
            ("6.2.0-M1", "6.2", True),
            ("6.2-M1", "6.2.0", True),
            ("6.2.0", "6.2.0.RELEASE", False),
            ("6.2.0.RELEASE", "6.2.0", False),
            ("6.2.0", "6.2", False),
            ("6.2", "6.2.0", False),
            ("6.2.0", "6.2.1.RELEASE", True),
            ("6.2.0", "6.2.0-1", True),
            ("6.2.0-1", "6.2.0", False),
            ("6.2.0-1", "6.2.0-2", True),
            ("6.2.0-1", "6.2.0-1.RELEASE", False),
            ("6.2.0", "6.2.0.1", True),
            ("v6.2.0-M1", "v6.2", True),
            ("v6.2.0", "v6.2.0-1", True),
        )
        for current, candidate, expected in cases:
            with self.subTest(current=current, candidate=candidate):
                path.write_text(original.replace(
                    f'junit-jupiter = "{self.pins["junit-jupiter"]}"',
                    f'junit-jupiter = "{current}"'))
                self.set_metadata(candidate, [candidate])
                update = f"junit-jupiter-api: {current} -> {candidate} available"
                if expected:
                    self.assertIn(update, self.run_report())
                else:
                    self.assertNotIn(update, self.run_report())

    def test_prerelease_pin_does_not_receive_older_final(self):
        self.edit("gradle/libs.versions.toml",
                  f'junit-jupiter = "{self.pins["junit-jupiter"]}"',
                  'junit-jupiter = "6.2.0-M1"')
        self.set_metadata("6.1.0", ["6.1.0"])
        self.assertNotIn("junit-jupiter-api: 6.2.0-M1 ->", self.run_report())

    def set_native_stubs(self, *, match=False, fail_refs=False, fail_commit=False,
                         fail_source=False):
        curl = self.bin / "curl"
        script = curl.read_text()
        start = script.index("*pypi.org*)")
        end = script.index("\n", start)
        script = (script[:start] + "*pypi.org*) printf '%s' '{\"version\":\"9.9.9\"}';;"
                  + script[end:])
        source_response = ("exit 22" if fail_source else
                           "printf '%s' 'GIT_TAG v" + ("9.9.9" if match else "1.0") + "'")
        script = script.replace("*) exit 95;;", f"*CMakeLists.txt*) {source_response};;\n*) exit 95;;")
        curl.write_text(script)
        self.native_calls = self.root / "native-calls"
        refs_response = "exit 97" if fail_refs else "printf '%s\\n' 'abc refs/tags/v0.9.0'"
        commit_response = "exit 98" if fail_commit else "printf '%s\\n' 'abcdef refs/tags/v0.9.0^{}'"
        (self.bin / "git").write_text(
            '#!/bin/sh\nprintf "%s\\n" "$*" >> "' + str(self.native_calls) + '"\n'
            + 'case "$*" in\n*--refs*) ' + refs_response + ';;\n'
            + '*) ' + commit_response + ';;\nesac\n')

    def test_failed_native_commit_lookup_sets_warning_summary(self):
        self.set_native_stubs(match=True, fail_commit=True)
        output = self.run_report()
        self.assertIn("resolving its commit failed", output)
        self.assertIn("Report has warnings", output)
        self.assertNotIn("no tag found", output)

    def test_routine_native_lag_is_informational(self):
        self.set_native_stubs()
        output = self.run_report()
        self.assertIn("mlx-c: no tag found", output)
        self.assertNotIn("WARNING:", output)
        self.assertNotIn("Report has warnings", output)

    def test_failed_native_tag_or_source_lookup_remains_warning(self):
        for failure in ("fail_refs", "fail_source"):
            with self.subTest(failure=failure):
                # Restore the baseline curl stub between variations.
                curl = self.bin / "curl"
                baseline = curl.read_text()
                try:
                    self.set_native_stubs(**{failure: True})
                    output = self.run_report()
                    self.assertIn("WARNING: mlx-c:", output)
                    self.assertIn("Report has warnings", output)
                    self.assertNotIn("no tag found", output)
                finally:
                    curl.write_text(baseline)

    def test_native_match_reports_resolved_commit(self):
        self.set_native_stubs(match=True)
        output = self.run_report()
        self.assertIn("Found: mlx-c v0.9.0 (abcdef)", output)
        self.assertNotIn("WARNING:", output)

    def test_latest_fallback_and_no_downgrade(self):
        self.set_metadata("1.0", [], tag="latest")
        output = self.run_report()
        self.assertNotIn("WARNING:", output)
        self.assertNotIn("-> 1.0 available", output)

    def test_all_prerelease_qualifiers_are_filtered(self):
        self.set_metadata("99.0-SNAPSHOT", [
            "98.0", "99.0-M1", "99.0-RC1", "99.0-alpha1",
            "99.0-beta1", "99.0-SNAPSHOT",
        ])
        output = self.run_report()
        self.assertIn("-> 98.0 available", output)
        self.assertNotIn("-> 99.0", output)

    def test_failed_metadata_lookup_warns(self):
        (self.bin / "curl").write_text("#!/bin/sh\nexit 22\n")
        output = self.run_report()
        self.assertIn("could not resolve the latest version", output)
        self.assertIn("Report has warnings", output)
        self.assertNotIn("All checked dependencies are up to date.", output)


if __name__ == "__main__":
    unittest.main()
