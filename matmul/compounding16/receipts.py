"""Lossless file format for a large experiment history.

Rank each program by position in the full program table. Only replace known
foreign keys, leaving arbitrary notes, study recipes and hashes intact.
Splitting both long tables keeps growing runs out of a single large file.
This codec is used only when exporting or inspecting an offline checkpoint.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

FORMAT="program-index-v1"
ROWS=100_000
INDEX={"programs":("parent",),"attempts":("parent","child"),"briefs":("parent",)}
MAX_PARTS=100_000


def names(count):
    if type(count) is not int or not 1<=count<=MAX_PARTS:
        raise ValueError("Invalid history part count")
    return ["ledger.json.gz"]+[f"ledger-{n:03}.json.gz" for n in range(1,count)]


def files(summary):
    version=summary.get("ledger_format")
    count=summary.get("ledger_parts",1)
    if version not in (FORMAT,None) or version is None and count!=1:
        raise ValueError("Unknown history format")
    return names(count)


def dump(folder,data,summary,rows=ROWS):
    if rows<1:raise ValueError("Invalid history size")
    program_keys={row["sha"]:i for i,row in enumerate(data["programs"])}
    if len(program_keys)!=len(data["programs"]):raise ValueError("Duplicate program digest")
    lengths={k:len(data[k]) for k in INDEX}
    count=max(1,(max(lengths.values())+rows-1)//rows)
    summary.update(ledger_format=FORMAT,ledger_parts=count)
    for i,name in enumerate(names(count)):
        payload={"format":FORMAT,"part":i,"total":count,"rows":rows,"lengths":lengths}
        if i==0:
            payload["extra"]={k:v for k,v in data.items() if k not in INDEX}
        for table,cols in INDEX.items():
            items=[]
            for src in data[table][i*rows:(i+1)*rows]:
                row=src.copy()
                for col in cols:
                    if row[col] is not None:
                        if row[col] not in program_keys: raise ValueError("Unknown program reference")
                        row[col]=program_keys[row[col]]
                items.append(row)
            payload[table]=items
        raw=json.dumps(payload,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
        (folder/name).write_bytes(gzip.compress(raw,compresslevel=5,mtime=0))


def read(path,summary=None):
    """Also read unindexed single-file ledgers written by earlier runs."""
    path=Path(path)
    def parse(f):
        with gzip.open(f,"rb") as stream:return json.load(stream)
    part=parse(path)
    version=part.get("format")
    if summary is not None and version!=summary.get("ledger_format"):
        raise ValueError("History format mismatch")
    if version is None:
        if summary is not None and summary.get("ledger_parts",1)!=1:raise ValueError("Missing indexed history")
        return part
    if version!=FORMAT:raise ValueError("Unrecognized ledger version")
    filenames=names(part["total"])
    if summary is not None and files(summary)!=filenames:
        raise ValueError("History part count mismatch")
    if set(part["lengths"])!=set(INDEX):raise ValueError("Wrong set of tables")
    result=part["extra"]
    if set(result)&INDEX.keys():raise ValueError("Duplicate history tables")
    result.update({k:[] for k in INDEX})
    size=part["rows"]
    lengths=part["lengths"]
    if (type(size) is not int or size<=0 or any(type(v) is not int or v<0 for v in lengths.values())
        or max(1,(max(lengths.values())+size-1)//size)!=len(filenames)):
        raise ValueError("Wrong history dimensions")
    for i,name in enumerate(filenames):
        if i:part=parse(path.with_name(name))
        if (part["format"]!=FORMAT or part["part"]!=i or part["total"]!=len(filenames)
            or part["rows"]!=size or part["lengths"]!=lengths or bool("extra" in part)!=(i==0)):
            raise ValueError("Inconsistent history headers")
        for table in INDEX:
            if len(part[table])!=max(0,min(size,lengths[table]-i*size)):
                raise ValueError("Truncated history table")
            result[table].extend(part[table])
    keys=[row["sha"] for row in result["programs"]]
    if len(set(keys))!=len(keys): raise ValueError("Repeated program")
    for table,cols in INDEX.items():
        for row in result[table]:
            for col in cols:
                j=row[col]
                if j is not None:
                    if type(j) is not int or not 0<=j<len(keys):
                        raise ValueError("Invalid program index")
                    row[col]=keys[j]
    return result
