

Step 1 -- allocate memory to your gpu ram and cpus ram seperately . You must explicity allocate GPU memory 


Step 2 --  Copy input array from cpu ram to gpu memory we just allocated 

step 3  Launch the kernel this is the moment of truth we tell gpu to execute ur kernel

Step 4 copy result from device to host 
once the gpu is finished we have to copy result back to see it 
 
step 5  Free gpu memory -- good hosuekeeping req us to free memory we allocated on device 
