
/* nvfp4 GPU bench: is the NVFP4 dot faster on the card than on the CPU, on the shape the dense layers use?
 * Reports parity against the CPU f32 dot (fp64 accumulate) and both times. GEMM_SPV overrides the shader. */
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

void dot_row_nvfp4_fast(const unsigned char *data, const float *x, long n_elems, float *out);
static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+1e-9*t.tv_nsec; }

static uint32_t *slurp(const char *p, size_t *n){
    FILE *f=fopen(p,"rb"); if(!f) return NULL;
    fseek(f,0,SEEK_END); long len=ftell(f); fseek(f,0,SEEK_SET);
    uint32_t *b=malloc((size_t)len); if(fread(b,1,(size_t)len,f)!=(size_t)len){fclose(f);return NULL;}
    fclose(f); *n=(size_t)len; return b;
}
static uint32_t memtype(VkPhysicalDevice pd, uint32_t bits, VkMemoryPropertyFlags want){
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd,&mp);
    for(uint32_t i=0;i<mp.memoryTypeCount;i++) if((bits&(1u<<i)) && (mp.memoryTypes[i].propertyFlags&want)==want) return i;
    return 0;
}
int main(int argc,char**argv){
    setvbuf(stdout,NULL,_IONBF,0);
    const int n_rows = argc>1?atoi(argv[1]):2304;
    const int n_in   = argc>2?atoi(argv[2]):2304;
    const int nt     = argc>3?atoi(argv[3]):64;
    if(n_in%64){ printf("n_in must be a multiple of 64\n"); return 2; }
    const size_t nb=(size_t)n_in/64, wbytes=(size_t)n_rows*nb*36;

    VkApplicationInfo ai={VK_STRUCTURE_TYPE_APPLICATION_INFO}; ai.apiVersion=VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici={VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo=&ai;
    VkInstance inst; if(vkCreateInstance(&ici,NULL,&inst)!=VK_SUCCESS){printf("no instance\n");return 77;}
    uint32_t npd=0; vkEnumeratePhysicalDevices(inst,&npd,NULL);
    VkPhysicalDevice *pds=calloc(npd,sizeof(*pds)); vkEnumeratePhysicalDevices(inst,&npd,pds);
    VkPhysicalDevice phys=VK_NULL_HANDLE; const char *nm="";
    /* Prefer the discrete NVIDIA adapter by vendor ID. Taking the first non-CPU device selected the Intel iGPU, which is
     * how a GPU-vs-CPU comparison can silently measure the wrong silicon. */
    for(uint32_t i=0;i<npd;i++){ VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(pds[i],&pp);
        if(pp.deviceType==VK_PHYSICAL_DEVICE_TYPE_CPU) continue;
        if(pp.vendorID==0x10DEu){ phys=pds[i]; nm=pp.deviceName; break; }
        if(!phys){ phys=pds[i]; nm=pp.deviceName; } }
    if(!phys){printf("no device\n");return 77;} printf("device: %s\n",nm);
    uint32_t nqf=0; vkGetPhysicalDeviceQueueFamilyProperties(phys,&nqf,NULL);
    VkQueueFamilyProperties *qf=calloc(nqf,sizeof(*qf)); vkGetPhysicalDeviceQueueFamilyProperties(phys,&nqf,qf);
    uint32_t qfam=0; for(uint32_t i=0;i<nqf;i++) if(qf[i].queueFlags&VK_QUEUE_COMPUTE_BIT){qfam=i;break;}
    float pr=1.0f; VkDeviceQueueCreateInfo qci={VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex=qfam; qci.queueCount=1; qci.pQueuePriorities=&pr;
    VkDeviceCreateInfo dci={VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.queueCreateInfoCount=1; dci.pQueueCreateInfos=&qci;
    VkDevice dev; if(vkCreateDevice(phys,&dci,NULL,&dev)!=VK_SUCCESS){printf("no dev\n");return 1;}
    VkQueue q; vkGetDeviceQueue(dev,qfam,0,&q);

    size_t spv_n=0; uint32_t *spv=slurp(getenv("NVFP4_SPV")?getenv("NVFP4_SPV"):"shaders/mul_mat_nvfp4.spv",&spv_n);
    if(!spv){printf("no spv\n");return 1;}
    VkShaderModuleCreateInfo smi={VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; smi.codeSize=spv_n; smi.pCode=spv;
    VkShaderModule sm; if(vkCreateShaderModule(dev,&smi,NULL,&sm)!=VK_SUCCESS){printf("no sm\n");return 1;}
    VkDescriptorSetLayoutBinding b[3];
    for(int i=0;i<3;i++){ b[i].binding=(uint32_t)i; b[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount=1; b[i].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT; b[i].pImmutableSamplers=NULL; }
    VkDescriptorSetLayoutCreateInfo dslci={VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount=3; dslci.pBindings=b;
    VkDescriptorSetLayout dsl; vkCreateDescriptorSetLayout(dev,&dslci,NULL,&dsl);
    VkPushConstantRange pcr={VK_SHADER_STAGE_COMPUTE_BIT,0,12};
    VkPipelineLayoutCreateInfo plci={VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount=1; plci.pSetLayouts=&dsl; plci.pushConstantRangeCount=1; plci.pPushConstantRanges=&pcr;
    VkPipelineLayout pl; vkCreatePipelineLayout(dev,&plci,NULL,&pl);
    VkComputePipelineCreateInfo cpci={VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT; cpci.stage.module=sm; cpci.stage.pName="main"; cpci.layout=pl;
    VkPipeline pipe; if(vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&cpci,NULL,&pipe)!=VK_SUCCESS){printf("no pipe\n");return 1;}
    VkDescriptorPoolSize ps={VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,3};
    VkDescriptorPoolCreateInfo dpci={VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets=1; dpci.poolSizeCount=1; dpci.pPoolSizes=&ps;
    VkDescriptorPool dp; vkCreateDescriptorPool(dev,&dpci,NULL,&dp);
    VkDescriptorSetAllocateInfo dsai={VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool=dp; dsai.descriptorSetCount=1; dsai.pSetLayouts=&dsl;
    VkDescriptorSet ds; vkAllocateDescriptorSets(dev,&dsai,&ds);

    const VkDeviceSize wsz=wbytes, xsz=(VkDeviceSize)nt*n_in*4, ysz=(VkDeviceSize)nt*n_rows*4;
    VkBufferCreateInfo bci={VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    VkBuffer bw,bx,by; VkDeviceMemory mw,mx,my;
    struct { VkBuffer *b; VkDeviceMemory *m; VkDeviceSize sz; VkBufferUsageFlags u; } bufs[3]={
        {&bw,&mw,wsz,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT},{&bx,&mx,xsz,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT},
        {&by,&my,ysz,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT}};
    for(int i=0;i<3;i++){ bci.size=bufs[i].sz; bci.usage=bufs[i].u;
        vkCreateBuffer(dev,&bci,NULL,bufs[i].b);
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev,*bufs[i].b,&mr);
        VkMemoryAllocateInfo mai={VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; mai.allocationSize=mr.size;
        mai.memoryTypeIndex=memtype(phys,mr.memoryTypeBits,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        vkAllocateMemory(dev,&mai,NULL,bufs[i].m); vkBindBufferMemory(dev,*bufs[i].b,*bufs[i].m,0); }

    unsigned char *w=malloc(wbytes); float *x=malloc((size_t)nt*n_in*4); float *yg=malloc((size_t)nt*n_rows*4);
    srand(5);
    for(size_t i=0;i<wbytes;i++) w[i]=(unsigned char)(rand()&0xFF);
    for(size_t i=0;i<(size_t)nt*n_in;i++) x[i]=((float)rand()/RAND_MAX-0.5f)*3.0f;
    void *pm;
    vkMapMemory(dev,mw,0,VK_WHOLE_SIZE,0,&pm); memcpy(pm,w,wbytes); vkUnmapMemory(dev,mw);
    vkMapMemory(dev,mx,0,VK_WHOLE_SIZE,0,&pm); memcpy(pm,x,(size_t)nt*n_in*4); vkUnmapMemory(dev,mx);

    VkDescriptorBufferInfo dbi[3]={{bw,0,VK_WHOLE_SIZE},{bx,0,VK_WHOLE_SIZE},{by,0,VK_WHOLE_SIZE}};
    VkWriteDescriptorSet ws[3];
    for(int i=0;i<3;i++){ memset(&ws[i],0,sizeof ws[i]); ws[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        ws[i].dstSet=ds; ws[i].dstBinding=(uint32_t)i; ws[i].descriptorCount=1;
        ws[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; ws[i].pBufferInfo=&dbi[i]; }
    vkUpdateDescriptorSets(dev,3,ws,0,NULL);

    VkCommandPoolCreateInfo cpi={VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpi.queueFamilyIndex=qfam;
    VkCommandPool cpool; vkCreateCommandPool(dev,&cpi,NULL,&cpool);
    VkCommandBufferAllocateInfo cbai={VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool=cpool; cbai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount=1;
    VkCommandBuffer cb; vkAllocateCommandBuffers(dev,&cbai,&cb);
    VkFenceCreateInfo fci={VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence; vkCreateFence(dev,&fci,NULL,&fence);

    const uint32_t pcv[3]={(uint32_t)n_in,(uint32_t)n_rows,(uint32_t)nt};
    double best=1e9;
    for(int rep=0;rep<3;rep++){
        vkResetFences(dev,1,&fence);
        VkCommandBufferBeginInfo bi={VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(cb,&bi);
        vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);
        vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&ds,0,NULL);
        vkCmdPushConstants(cb,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,12,pcv);
        vkCmdDispatch(cb,(uint32_t)n_rows,1,1);
        vkEndCommandBuffer(cb);
        VkSubmitInfo si={VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount=1; si.pCommandBuffers=&cb;
        double t0=now();
        vkQueueSubmit(q,1,&si,fence); vkWaitForFences(dev,1,&fence,VK_TRUE,UINT64_MAX);
        double t1=now(); if(t1-t0<best) best=t1-t0;
        vkResetCommandBuffer(cb,0);
    }
    vkMapMemory(dev,my,0,VK_WHOLE_SIZE,0,&pm); memcpy(yg,pm,(size_t)nt*n_rows*4); vkUnmapMemory(dev,my);

    /* Per (token,row): the first version compared every token against the LAST token's CPU result, which is not a parity
     * test at all. */
    float *yc=malloc((size_t)nt*n_rows*4);
    double t2=now();
    for(int t=0;t<nt;t++)
        for(int o=0;o<n_rows;o++) dot_row_nvfp4_fast(w+(size_t)o*nb*36, x+(size_t)t*n_in, n_in, &yc[(size_t)t*n_rows+o]);
    double t3=now();
    double mm=0, mx2=0; int wt=-1, wo=-1;
    for(int t=0;t<nt;t++) for(int o=0;o<n_rows;o++){
        const size_t k=(size_t)t*n_rows+o;
        double d=fabs((double)yg[k]-(double)yc[k]); if(d>mm){mm=d;wt=t;wo=o;}
        double rel=d/(fabs((double)yc[k])>1e-6?fabs((double)yc[k]):1.0); if(rel>mx2)mx2=rel; }
    printf("PARITY maxabs=%.3e maxrel=%.3e (t=%d row=%d gpu=%.6g cpu=%.6g)\n",mm,mx2,wt,wo,
           wt>=0?yg[(size_t)wt*n_rows+wo]:0.0, wt>=0?yc[(size_t)wt*n_rows+wo]:0.0);
    if (getenv("NV4_SHOW")) {
        for (int o = 0; o < (n_rows < 4 ? n_rows : 4); ++o)
            printf("  row %d  gpu=%.6g  cpu=%.6g\n", o, yg[o], yc[o]);
    }
    printf("GPU  %.2f ms  (%.2f G elem/s)\n", best*1e3, (double)n_rows*n_in/(double)nt/best/1e9*nt);
    printf("CPU  %.2f ms  (%.2f G elem/s)  for nt=%d\n", (t3-t2)*1e3, (double)n_rows*n_in*nt/(t3-t2)/1e9, nt);
    printf("ratio CPU/GPU = %.2fx\n", (t3-t2)/best);
    return 0;
}
