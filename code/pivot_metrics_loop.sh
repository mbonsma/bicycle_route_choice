#usage: bash pivot_metrics_loop.sh params_grid.txt

while read line
do 
  d=$(echo $line | cut -d" " -f1)
  n=$(echo $line | cut -d" " -f2)
  echo $line
  python pivot_metrics_script.py --n $n --detour $d --k 150
done < $1
