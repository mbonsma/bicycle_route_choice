#usage: bash biogeme_loop.sh params_grid.txt
while read line
do 
  d=$(echo $line | cut -d" " -f1)
  n=$(echo $line | cut -d" " -f2)
  echo $line
  python biogeme_script.py --n $n --detour $d --k 150 --roadclass False
done < $1
