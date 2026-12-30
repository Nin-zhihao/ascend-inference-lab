"""Apply the measured weight-first dequantization order to the pinned CPU checkout."""
from pathlib import Path
import sys
p=Path(sys.argv[1]);s=p.read_text();before='        return (torch.from_numpy(o).float()*scale[:,None]*ws).bfloat16()';after='''        acc=torch.from_numpy(o).float()
        if self.weight_first:
            return (acc*ws*scale[:,None]).bfloat16()
        return (acc*scale[:,None]*ws).bfloat16()''';tag='        self.store=ExpertStore(path);';assert s.count(before)==s.count(tag)==1 and 'self.weight_first' not in s;p.write_text(s.replace(tag,"        self.weight_first = os.environ.get('STRATA_K_WEIGHT_FIRST') == '1'\n"+tag).replace(before,after))
