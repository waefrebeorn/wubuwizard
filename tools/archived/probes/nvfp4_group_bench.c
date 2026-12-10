
/* nvfp4_group_bench: does the GROUPED nvfp4 kernel produce the expert rows the CPU produces, and how fast?
 * Mirrors the lane's contract: expo[e] = (position << 24) | (expert_row_base), q8_0 activation with one scale per 32.
 */
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef ROWS_PER_WG
#define ROWS_PER_WG 4          /* must match shaders/nvfp4_group.comp's default or the grid covers half the rows */
#endif
#include <math.h>
#include <time.h>
#include <vulkan/vulkan.h>

void dot_row_nvfp4_fast(const unsigned char *, const float *, long, float *);
float ue4m3_to_f32(unsigned char);
static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+1e-9*t.tv_nsec; }
static uint32_t *slurp(const char *p,size_t *n){ FILE*f=fopen(p,"rb"); if(!f)return NULL; fseek(f,0,SEEK_END);
    long l=ftell(f); fseek(f,0,SEEK_SET); uint32_t*b=malloc((size_t)l);
    if(fread(b,1,(size_t)l,f)!=(size_t)l){fclose(f);return NULL;} fclose(f); *n=(size_t)l; return b; }
static uint32_t memt(VkPhysicalDevice pd,uint32_t bits,VkMemoryPropertyFlags w){
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd,&mp);
    for(uint32_t i=0;i<mp.memoryTypeCount;i++) if((bits&(1u<<i))&&(mp.memoryTypes[i].propertyFlags&w)==w) return i; return 0; }

int main(int argc,char**argv)
{
    setvbuf(stdout,NULL,_IONBF,0);
    const int n_exps = argc>1?atoi(argv[1]):4;
    const int n_out  = argc>2?atoi(argv[2]):32;
    const int n_in   = argc>3?atoi(argv[3]):256;
    const int n_pos  = argc>4?atoi(argv[4]):2;
    const int n_experts = 8;                       /* distinct expert tensors available */
    const int nblk=(n_in/64), rows_tot=n_experts*n_out;
    const size_t wbytes=(size_t)rows_tot*nblk*36;
    unsigned char *w=malloc(wbytes); srand(11);
    for(size_t i=0;i<wbytes;i++) w[i]=(unsigned char)(rand()&0xFF);

    /* Payload = the 32 CODE bytes per block, scales separate: the same split the lane's cache_upload_iq() makes for ty40.
     * Uploading raw 36-byte blocks here after that change made every large case disagree while the small ones had passed. */
    uint32_t *wp=malloc((size_t)rows_tot*nblk*8*sizeof(uint32_t));
    for(size_t r=0;r<(size_t)rows_tot;r++)
        for(int b=0;b<nblk;b++)
            memcpy(wp+(r*(size_t)nblk+b)*8, w+(r*(size_t)nblk+b)*36+4, 32);
    float *wd=malloc((size_t)rows_tot*nblk*4*sizeof(float));
    for(size_t b=0;b<(size_t)rows_tot*nblk;b++)
        for(int s=0;s<4;s++) wd[b*4+s]=ue4m3_to_f32(w[b*36+s]);

    /* activations: q8_0 with one scale per 32, exactly as in2_q8_0_quantise lays them out */
    const int ngrp = n_in/32;
    int *aq = malloc((size_t)n_pos*ngrp*8*sizeof(int));
    float *as = malloc((size_t)n_pos*ngrp*sizeof(float));
    float *xr = malloc((size_t)n_pos*n_in*sizeof(float));
    float *xf = malloc((size_t)n_pos*n_in*sizeof(float));
    for(int p=0;p<n_pos;p++){
        for(int g=0;g<ngrp;g++){
            float amax=0;
            for(int i=0;i<32;i++){ xf[p*n_in+g*32+i]=((float)rand()/RAND_MAX-0.5f)*3.0f;
                float a=fabsf(xf[p*n_in+g*32+i]); if(a>amax)amax=a; }
            /* NV4_UNIT: every activation is exactly 1.0 (q=1, scale=1), so both sides reduce to a pure weight sum. The
             * scale has to be forced BEFORE xr is built -- forcing only as_[] left the CPU reference fed 1/86th-sized
             * activations and looked like a kernel disagreement. */
            const int unit=getenv("NV4_UNIT")!=NULL;
            float sc=unit?1.0f:(amax>0?amax/127.0f:0.f); as[p*ngrp+g]=sc;
            const float inv=sc>0?1.0f/sc:0.f;
            int *words=aq+(size_t)(p*ngrp+g)*8;
            memset(words,0,8*sizeof(int));
            for(int i=0;i<32;i++){
                float v=xf[p*n_in+g*32+i]*inv; v=v>127?127:(v<-127?-127:v);
                int qq=(int)lrintf(v); if(unit) qq=1;
                words[i>>2] |= (qq&0xFF) << (8*(i&3));
                xr[p*n_in+g*32+i]=(float)qq*sc;
            }
        }
    }
    uint32_t *expo=malloc((size_t)n_exps*sizeof(uint32_t));
    for(int e=0;e<n_exps;e++){
        const int pos=e/n_exps*0 + (e % n_pos);
        const int idx=(e/n_pos)%n_experts;
        expo[e]=((uint32_t)pos<<24)|((uint32_t)idx*n_out);
    }

    VkApplicationInfo ai={VK_STRUCTURE_TYPE_APPLICATION_INFO}; ai.apiVersion=VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici={VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo=&ai;
    VkInstance inst; if(vkCreateInstance(&ici,NULL,&inst)!=VK_SUCCESS){printf("no inst\n");return 77;}
    uint32_t npd=0; vkEnumeratePhysicalDevices(inst,&npd,NULL);
    VkPhysicalDevice *pds=calloc(npd,sizeof(*pds)); vkEnumeratePhysicalDevices(inst,&npd,pds);
    VkPhysicalDevice phys=VK_NULL_HANDLE; const char*nm="";
    for(uint32_t i=0;i<npd;i++){ VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(pds[i],&pp);
        if(pp.deviceType==VK_PHYSICAL_DEVICE_TYPE_CPU) continue;
        if(pp.vendorID==0x10DEu){phys=pds[i];nm=pp.deviceName;break;} if(!phys){phys=pds[i];nm=pp.deviceName;} }
    if(!phys){printf("no dev\n");return 77;} printf("device: %s\n",nm);
    uint32_t nqf=0; vkGetPhysicalDeviceQueueFamilyProperties(phys,&nqf,NULL);
    VkQueueFamilyProperties *qf=calloc(nqf,sizeof(*qf)); vkGetPhysicalDeviceQueueFamilyProperties(phys,&nqf,qf);
    uint32_t qfam=0; for(uint32_t i=0;i<nqf;i++) if(qf[i].queueFlags&VK_QUEUE_COMPUTE_BIT){qfam=i;break;}
    float pr=1.f; VkDeviceQueueCreateInfo qci={VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex=qfam; qci.queueCount=1; qci.pQueuePriorities=&pr;
    VkDeviceCreateInfo dci={VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.queueCreateInfoCount=1; dci.pQueueCreateInfos=&qci;
    VkDevice dev; if(vkCreateDevice(phys,&dci,NULL,&dev)!=VK_SUCCESS){printf("no dev2\n");return 1;}
    VkQueue q; vkGetDeviceQueue(dev,qfam,0,&q);

    size_t sn=0; uint32_t*spv=slurp(getenv("NV4G_SPV")?getenv("NV4G_SPV"):"shaders/nvfp4_group.spv",&sn);
    if(!spv){printf("no spv\n");return 1;}
    VkShaderModuleCreateInfo smi={VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; smi.codeSize=sn; smi.pCode=spv;
    VkShaderModule sm; vkCreateShaderModule(dev,&smi,NULL,&sm);
    VkDescriptorSetLayoutBinding bl[6];
    for(int i=0;i<6;i++){ bl[i].binding=(uint32_t)i; bl[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bl[i].descriptorCount=1; bl[i].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT; bl[i].pImmutableSamplers=NULL; }
    VkDescriptorSetLayoutCreateInfo dl={VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dl.bindingCount=6; dl.pBindings=bl; VkDescriptorSetLayout dsl; vkCreateDescriptorSetLayout(dev,&dl,NULL,&dsl);
    VkPushConstantRange pcr={VK_SHADER_STAGE_COMPUTE_BIT,0,12};
    VkPipelineLayoutCreateInfo plc={VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plc.setLayoutCount=1; plc.pSetLayouts=&dsl; plc.pushConstantRangeCount=1; plc.pPushConstantRanges=&pcr;
    VkPipelineLayout pl; vkCreatePipelineLayout(dev,&plc,NULL,&pl);
    VkComputePipelineCreateInfo cp={VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT; cp.stage.module=sm; cp.stage.pName="main"; cp.layout=pl;
    VkPipeline pipe; vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&cp,NULL,&pipe);
    VkDescriptorPoolSize dps={VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,6};
    VkDescriptorPoolCreateInfo dpc={VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpc.maxSets=1; dpc.poolSizeCount=1; dpc.pPoolSizes=&dps;
    VkDescriptorPool dp; vkCreateDescriptorPool(dev,&dpc,NULL,&dp);
    VkDescriptorSetAllocateInfo dsa={VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsa.descriptorPool=dp; dsa.descriptorSetCount=1; dsa.pSetLayouts=&dsl;
    VkDescriptorSet ds; vkAllocateDescriptorSets(dev,&dsa,&ds);

    const VkDeviceSize sz[6]={(VkDeviceSize)rows_tot*nblk*32,(VkDeviceSize)rows_tot*nblk*16,(VkDeviceSize)n_pos*ngrp*32,
                              (VkDeviceSize)n_pos*ngrp*4,(VkDeviceSize)n_exps*n_out*4,(VkDeviceSize)n_exps*4};
    void *srcbuf[6]={wp,wd,aq,as,NULL,expo};
    VkBuffer bu[6]; VkDeviceMemory me[6];
    for(int i=0;i<6;i++){
        VkBufferCreateInfo bci={VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size=sz[i]; bci.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        vkCreateBuffer(dev,&bci,NULL,&bu[i]);
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev,bu[i],&mr);
        VkMemoryAllocateInfo mai={VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; mai.allocationSize=mr.size;
        mai.memoryTypeIndex=memt(phys,mr.memoryTypeBits,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        vkAllocateMemory(dev,&mai,NULL,&me[i]); vkBindBufferMemory(dev,bu[i],me[i],0);
        void *pm; vkMapMemory(dev,me[i],0,VK_WHOLE_SIZE,0,&pm);
        if(srcbuf[i]) memcpy(pm,srcbuf[i],(size_t)sz[i]); else memset(pm,0,(size_t)sz[i]);
        vkUnmapMemory(dev,me[i]);
    }
    VkDescriptorBufferInfo dbi[6]; VkWriteDescriptorSet wr[6];
    for(int i=0;i<6;i++){ dbi[i].buffer=bu[i]; dbi[i].offset=0; dbi[i].range=VK_WHOLE_SIZE;
        memset(&wr[i],0,sizeof wr[i]); wr[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wr[i].dstSet=ds;
        wr[i].dstBinding=(uint32_t)i; wr[i].descriptorCount=1;
        wr[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr[i].pBufferInfo=&dbi[i]; }
    vkUpdateDescriptorSets(dev,6,wr,0,NULL);

    VkCommandPoolCreateInfo cpl={VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpl.queueFamilyIndex=qfam;
    VkCommandPool cp2; vkCreateCommandPool(dev,&cpl,NULL,&cp2);
    VkCommandBufferAllocateInfo cba={VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cba.commandPool=cp2; cba.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; cba.commandBufferCount=1;
    VkCommandBuffer cb; vkAllocateCommandBuffers(dev,&cba,&cb);
    VkFenceCreateInfo fci={VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fen; vkCreateFence(dev,&fci,NULL,&fen);

    const uint32_t pcv[3]={(uint32_t)n_out,(uint32_t)nblk,(uint32_t)n_exps};
    /* The grid MUST agree with the shader's ROWS_PER_WG. Hard-coding 8 here while compiling the shader with 4 made every
     * row outside the covered range come back 0 and reported a 10.9x "win" -- a fake speedup caught only by the parity. */
    const uint32_t per=(uint32_t)((n_out+ROWS_PER_WG-1)/ROWS_PER_WG), groups=(uint32_t)n_exps*per;
    double best=1e9;
    for(int rep=0;rep<5;rep++){
        vkResetFences(dev,1,&fen);
        VkCommandBufferBeginInfo bi={VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(cb,&bi);
        vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);
        vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&ds,0,NULL);
        vkCmdPushConstants(cb,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,12,pcv);
        vkCmdDispatch(cb,groups,1,1);
        vkEndCommandBuffer(cb);
        VkSubmitInfo si={VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount=1; si.pCommandBuffers=&cb;
        double t0=now(); vkQueueSubmit(q,1,&si,fen); vkWaitForFences(dev,1,&fen,VK_TRUE,UINT64_MAX);
        double t1=now(); if(t1-t0<best)best=t1-t0; vkResetCommandBuffer(cb,0);
    }
    float *yg=malloc((size_t)n_exps*n_out*4); void *pm;
    vkMapMemory(dev,me[4],0,VK_WHOLE_SIZE,0,&pm); memcpy(yg,pm,(size_t)n_exps*n_out*4); vkUnmapMemory(dev,me[4]);

    double mm=0,mx=0; int we=-1,wr2=-1,we2=-1,wr2b=-1; float *yc=malloc((size_t)n_exps*n_out*4);
    double t2=now();
    for(int e=0;e<n_exps;e++){
        const int pos=(int)(expo[e]>>24), base=(int)(expo[e]&0xFFFFFFu);
        for(int r=0;r<n_out;r++){
            dot_row_nvfp4_fast(w+(size_t)(base+r)*nblk*36, xr+ (size_t)pos*n_in, n_in, &yc[(size_t)e*n_out+r]);
        }
        for(int r=0;r<n_out;r++){
            const size_t k=(size_t)e*n_out+r;
            double d=fabs((double)yg[k]-(double)yc[k]); if(d>mm){mm=d;we=e;wr2=r;}
            /* The worst RELATIVE element is usually not the worst ABSOLUTE one. Printing maxabs' location beside maxrel's
             * value made this line read as "gpu=46546.1 cpu=46546.1, maxrel=3.1e-2" -- two numbers that contradict each
             * other because they come from different elements. Track both sites. */
            double rel=d/(fabs((double)yc[k])>1e-6?fabs((double)yc[k]):1.0); if(rel>mx){mx=rel;we2=e;wr2b=r;}
        }
    }
    /* Hand dequantise, no shared code with either side: the whole point is a third opinion. */
    {
        static const float KV[16]={0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
        const unsigned char *row=w;   /* e=0, row=0, pos=0 */
        double ref=0;
        for(int i=0;i<n_in;i++){
            const int blk=i>>6, within=i&63, s=within>>4, j=within&15;
            const unsigned char *b=row+(size_t)blk*36;
            const int bo=4+s*8+(j&7);
            const int nib=(j<8)?(b[bo]&0xF):(b[bo]>>4);
            ref += (double)KV[nib]*(double)ue4m3_to_f32(b[s]);
        }
        printf("REF(hand) e0r0=%.6f   GPU=%.6f   CPU=%.6f\n",ref,(double)yg[0],(double)yc[0]);
    }
    double t3=now();
    printf("PARITY maxabs=%.3e at (e=%d row=%d) gpu=%.6g cpu=%.6g\n", mm, we, wr2,
           we>=0?yg[(size_t)we*n_out+wr2]:0.0, we>=0?yc[(size_t)we*n_out+wr2]:0.0);
    printf("PARITY maxrel=%.3e at (e=%d row=%d) gpu=%.6g cpu=%.6g\n", mx, we2, wr2b,
           we2>=0?yg[(size_t)we2*n_out+wr2b]:0.0, we2>=0?yc[(size_t)we2*n_out+wr2b]:0.0);
    printf("GPU %.3f ms for %d entries x %d rows x %d in  | CPU %.3f ms\n",
           best*1e3,n_exps,n_out,n_in,(t3-t2)*1e3);
    printf("ratio CPU/GPU = %.2fx\n",(t3-t2)/best);
    return 0;
}
