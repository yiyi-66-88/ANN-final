#!/bin/bash
for i in {1..100}
do
    python3 adaptive_ann_router.py > /dev/null
done
