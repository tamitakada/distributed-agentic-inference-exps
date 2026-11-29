#!/bin/bash
# usage: ./sweep.sh <receiver_ip> <label>
RX=$1; LABEL=$2
SIZES="50M 100M 250M 500M 1G 2500M 5G 10G 25G 50G 100G 200G"
echo "size,rep,t_start,t_end" > times_$LABEL.csv
for s in $SIZES; do
  for r in 1 2 3 4 5; do
    t0=$(date +%s.%N)
    iperf3 -c $RX -n $s -P 1 -C bbr -J > iperf_${LABEL}_${s}_${r}.json
    t1=$(date +%s.%N)
    echo "$s,$r,$t0,$t1" >> times_$LABEL.csv
    sleep 15
  done
done
