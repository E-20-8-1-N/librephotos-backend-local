import re
import shutil
import tempfile
from pathlib import Path

PAM_SOURCE = Path("/etc/pam.d")
PAM_DIRECTORY = Path("/run/librephotos-pam/current")
PAM_TYPES = ("auth", "account", "password", "session")
DEBIAN_INCLUDE = re.compile(r"^\s*@include\s+(\S+)\s*(?:#.*)?$")
NATIVE_INCLUDE = re.compile(
    r"^(\s*-?(?:auth|account|password|session)\s+(?:include|substack)\s+)(\S+)(.*)$"
)


def translated_rules(text: str, source: Path, destination: Path) -> str:
    def relocated(name: str) -> str:
        path = Path(name)
        if path.is_absolute() and path.is_relative_to(source):
            return str(destination / path.relative_to(source))
        return name

    lines: list[str] = []
    for line in text.splitlines():
        included = DEBIAN_INCLUDE.fullmatch(line)
        if included is not None:
            name = relocated(included[1])
            lines.extend(f"{kind} include {name}" for kind in PAM_TYPES)
            continue
        if line.lstrip().startswith("@include"):
            raise ValueError("Invalid PAM include directive")
        native = NATIVE_INCLUDE.fullmatch(line)
        if native is not None:
            lines.append(native[1] + relocated(native[2]) + native[3])
        else:
            lines.append(line)
    return "\n".join(lines) + "\n"


def prepare_pam_config(
    source: Path = PAM_SOURCE, destination: Path = PAM_DIRECTORY
) -> Path:
    if not (source / "login").is_file():
        raise ValueError("The PAM login service configuration is missing")
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    destination.parent.chmod(0o700)
    staged = Path(tempfile.mkdtemp(prefix="policies-", dir=destination.parent))
    try:
        for path in sorted(source.iterdir()):
            if path.is_file():
                target = staged / path.name
                target.write_text(
                    translated_rules(path.read_text(encoding="utf-8"), source, staged),
                    encoding="utf-8",
                )
                target.chmod(0o600)
        ready = staged.with_suffix(".ready")
        ready.symlink_to(staged.name, target_is_directory=True)
        ready.replace(destination)
    except OSError, ValueError:
        staged.with_suffix(".ready").unlink(missing_ok=True)
        shutil.rmtree(staged)
        raise
    return staged
