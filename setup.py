"""ctypes uses native DLLs without linking to a particular CPython ABI."""
from pathlib import Path
import sysconfig

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel


class NativeDistribution(Distribution):
    def has_ext_modules(self):
        return True


class WindowsWheel(bdist_wheel):
    def get_tag(self):
        return "py3", "none", "win_amd64"

    def run(self):
        if sysconfig.get_platform() != "win-amd64":
            raise RuntimeError("Build the wheel on 64-bit x86 Windows")
        for variant in ("v2", "v3"):
            dll = Path("python") / f"tiffcodec_{variant}.dll"
            if not dll.is_file():
                raise FileNotFoundError(f"Missing {dll}. Run build.bat first.")
        super().run()


setup(distclass=NativeDistribution, cmdclass={"bdist_wheel": WindowsWheel})
