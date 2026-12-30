"""Permit eager MTP solely in an isolated, explicit diagnostic overlay."""
import argparse
from pathlib import Path

from make_piecewise_probe_overlay import replace_once


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('overlay', type=Path)
    dst = parser.parse_args().overlay / 'expert_offload' / 'config.py'
    replace_once(dst, 'from dataclasses import dataclass', 'from dataclasses import dataclass\nimport os')
    replace_once(dst, '''        if getattr(vllm_config, "speculative_config", None) is not None:
            errors.append("speculative decoding/MTP is unsupported")''', '''        spec = getattr(vllm_config, "speculative_config", None)
        if spec is not None:
            isolated_mtp = (os.environ.get("STRATA_EAGER_MTP_DIAGNOSTIC") == "1" and model.enforce_eager
                            and spec.method == "mtp" and spec.num_speculative_tokens in (1, 2)
                            and self.policy == "cache" and self.fallback_mode == "demand"
                            and not (vllm_config.additional_config or {}).get("multistream_overlap_shared_expert"))
            if not isolated_mtp:
                errors.append("speculative decoding/MTP is unsupported")''')


if __name__ == '__main__':
    main()
