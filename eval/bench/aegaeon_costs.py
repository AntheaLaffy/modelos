"""Explicit caller-supplied cost fits, with source labels and no calibration.

All coefficients are supplied, not measured or guessed by this loader. Sources
are descriptive provenance, not an assertion that a fit is a valid measurement.
No paper example constants, nearest-neighbour fallback or hidden costs exist.
"""
import json
from math import fsum,isfinite
from pathlib import Path
from eval.bench.aegaeon_controller import Costs


class SuppliedCosts:
    def __init__(self, payload):
        self.prefills=self._rows(payload['prefill'],lambda r:r['model'])
        self.decodes=self._rows(payload['decode'],lambda r:r['model'])
        self.transitions=self._rows(payload['transition'],
                    lambda r:(r['kind'],r['from_model'],r['to_model']))
        self.sources=[row['source'] for rows in
                      (self.prefills,self.decodes,self.transitions) for row in rows.values()]

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    @staticmethod
    def _rows(rows,key):
        result={}
        for row in rows:
            identity=key(row)
            if identity in result:
                raise ValueError('Duplicate cost fit: '+str(identity))
            if not isinstance(row['source'],str) or not row['source'].strip():
                raise ValueError('Cost source label required')
            result[identity]=row
        return result

    @staticmethod
    def _evaluate(row, features, allow_zero=False):
        coefficients=row['coefficients']
        if set(coefficients)!=set(features):
            raise ValueError('Cost coefficients must describe all explicit features')
        if any(not isfinite(value) for value in coefficients.values()):
            raise ValueError('Finite cost coefficients required')
        value=fsum(coefficients[key]*quantity for key,quantity in features.items())
        if not isfinite(value) or value < 0 or (not allow_zero and value==0):
            raise ValueError('Cost fit produced an invalid execution/transition estimate')
        return value

    def prefill(self,ticket):
        return self._evaluate(self.prefills[ticket.model],
                              {'constant':1,'prompt_tokens':ticket.prompt_tokens})

    def decode(self,work):
        return self._evaluate(self.decodes[work.model],
                 {'constant':1,'requests':len(work.tickets),
                  'context_tokens':self._tokens(work)})

    @staticmethod
    def _tokens(work):
        return sum(ticket.prompt_tokens+ticket.output_tokens for ticket in work.tickets)

    def transition(self,previous,work):
        if previous is None:
            kind,source,source_tokens='activate',None,0
        elif previous.model!=work.model:
            kind,source,source_tokens='weights',previous.model,self._tokens(previous)
        elif set(previous.request_ids)!=set(work.request_ids):
            kind,source,source_tokens='kv',previous.model,self._tokens(previous)
        else:
            # The controller issues no park/wake command on this exact path.
            return 0.0
        row=self.transitions[(kind,source,work.model)]
        return self._evaluate(row,{'constant':1,'source_tokens':source_tokens,
                                   'target_tokens':self._tokens(work)},allow_zero=True)

    def callbacks(self):
        return Costs(self.prefill,self.decode,self.transition)
