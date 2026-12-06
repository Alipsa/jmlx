#!/usr/bin/env python3
"""Offline integration checks for the selected-dependency report (requires zsh)."""

import os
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
        return result.stdout + result.stderr

    def test_stable_pins_ignore_prereleases_and_match_build_src(self):
        output = self.run_report()
        self.assertNotIn("WARNING:", output)
        self.assertIn("-> 98.0.0 available", output)
        self.assertNotIn("99.0.0-M1 available", output)
        self.assertIn("(all pins match the catalog)", output)

    def test_prerelease_pin_can_receive_prerelease_update(self):
        self.edit("gradle/libs.versions.toml", 'junit-jupiter = "6.1.3"',
                  'junit-jupiter = "6.2.0-M1"')
        output = self.run_report()
        self.assertIn("junit-jupiter-api: 6.2.0-M1 -> 99.0.0-M1 available", output)
        self.assertIn("buildSrc JUnit: 6.1.3 differs from catalog 6.2.0-M1", output)

    def test_each_duplicated_pin_warns_on_drift(self):
        for pin in ('8.11.0', '14.4.0', '1.36.1', '6.1.3'):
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

    def test_missing_and_unsupported_declarations_warn(self):
        self.edit("gradle/libs.versions.toml", 'checkstyle = "14.4.0"', '# missing')
        self.edit("gradle/libs.versions.toml", 'version = "8.11.0"',
                  'version.ref = "spotless"')
        output = self.run_report()
        self.assertIn("com.puppycrawl.tools:checkstyle: could not parse", output)
        self.assertIn("com.diffplug.spotless: could not parse", output)
        self.assertIn("buildSrc Checkstyle: could not parse", output)
        self.edit("buildSrc/build.gradle", "googleJavaFormat('1.36.1')", "googleJavaFormat()")
        self.assertIn("buildSrc google-java-format: could not parse", self.run_report())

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
