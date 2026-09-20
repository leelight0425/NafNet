#include<opencv2/opencv.hpp>
#include<vector>
using namespace std;
using namespace cv;
int main(){
    Mat image=imread('image.jpg');
    Mat gray;
    cvtCOlOR(image,gray,COLOR_BGR2GRAY);
    Mat blur;
    GussianBlur(gray,blur,(3,3),0);
    Mat binary;
    threshold(blur,binary,100,255,THRESH_BINARY);
    Mat kernel=getStructingElement(MORPH_RECT,size(3,3));
    morphologyEx(binary,binary,MORPH_OPEN,kernel);
    morphologyEx(binary,binary,MORPH_CLOSE,kernel);
    vector<vector<int>> contours;
    findContours(binary,contours,RETR_EXTERNAL,CHAIN_APPROX_SIMPLE);
    for(int i=0;i<contours.size(),i++){
        area=contourArea(contour[i]);
        if(area<200) continue;
        Rect rect=boundingRect(contours[i]);
        int h=rect.height;
        int w=rect.width;
        doubel ratio=h/w;
        if(ratio>0.5&&ratio<2){
            rectangle(image,rect,Scalar(0,0,255),2);
        }
    }
    
}
void detect(const Mat& src,Mat & res){
    Mat gray;
    cvtCOlOR(src,gray,CV_BGR2GRAY);
    Mat blur;
    GussianBlur(gray,blur);
    Mat binary;
    threshold(blur,binary,100,255,THRESH_BINARY);
    Mat kernel getStructElement(MORPH_RECT,size(3,3));
    morphologyEx(binary,binary,MORPH_OPEN,kernel);
    morphologyEx(binary,binary,MORPH_ CLOSE,kernel);
    vector<vector<int>> contours;
    findContours(binary,contours,RETR_EXTERNEL,CHAIN_APPROX_SIMPLE);
    for(int i=0,i<contours.size(),i++){
        int area=contourArea(contours[i]);
        if(area<200) continue;
        Rect rect=boundingRect(contours[i]);
        int h=rect.height,w=rect.width;
        float ratio=h/w;
        if(h>0.5&&h<2){
            rectangle(res,rect,Scalar(0,0,255),2);
        }
    }

}
Mat noneMaxSuppression(const Mat& magnitude,const Mat& angel){
    int h=angle.rows;
    int w=angle.cols;
    Mat::Zero(h,w,CV_32F);
    
    for(int x=0;x<h,x++){
        for(int y=0;y<w,y++){
            int mag1=0;
            int mag2=0;
            int dir=angle.at(y,x);
            int mag=magnitude.at(y,x);
            if(dir<22.5||dir>157.5){
                mag1=magnitude.at<float>(y,x+1);
                mag2=magnitude.at<float>(y,x-1);
            }
            if(dir>22.5&&dir<67.5){
                mag1=magnitude.at<float>(y-1,x+1);
                mag2=magnitude.at<float>(y+1,x-1);
            }
            if(dir<112.5&&dir>67.5){
                mag1=magnitude.at<float>(y-1,x);
                mag2=magnitude.at<float>(y+1,x);
            }
            if(dir<157.5&&dir>112.5){
                mag1=magnitude.at<float>(y-1,x+1);
                mag2=magnitude.at<float>(y+1,x-1);
            }
            if(mag>mag1&&mag>mag2){
                nms.at<float>(y,x)=mag;
            }
            
        }
    }   
    return nms;
}
void GussianBlur(const Mat& src,Mat& blur,Mat& kernel,int ksize,int sigma){
    kernel=Mat:Zero(ksize,CV_32F);
    radius=ksize/2;
    for(int i=0;i<ksize;i++){
        int x=i-radius;
        kernel[i]=exp((-x*x)/2*sigma*sigma);
        sum+=kernel[i];
    }
    for(auto& v:kernel)/=sum;
    int h=src.rows();
    int w=src.cols();
    blur= Mat::Zero(src.size,CV_32F);
    for(int i=0;i<h;i++){
        for(int j=0;j<w;j++){
            int sum=0;
            for(int dx=0;dx<ksize;dx++){
                int xx=j+dx-radius;
                sum+=blur.at<float>(i,xx)*kernela.at<float>(dx);

            }
            blur.at<float>(i,j)=sum;
        }
    }

}
void sobel(const Mat& src,Mat& magnitude,Mat& angle){
    gradX=Mat::Zero(src.size(),CV-32F);
    gradY=Mat::Zero(src.size(),CV-32F);
    int h=src.rows(),w=src.cols();
    const int kx[3][3]={{-1,0,1},[-2,0,2],[-1,0,1]};
    const int ky[3][3]=kx.t()
    for(int i=0;i<h;i++){
        for(int j=0;j<w;j++){
            int sum=0;
            for(di=-1;di<=1;di++){
                for(dj=-1;dj<=1;dj++){
                    x=dj+j;
                    y=di+i;
                    sum+=src.at<float>(y,x)*kx[di+1][dj+1];

                }
            }
            gradX.at<float>(i,j)=sum;
        }
    }
    for(int i=0;i<h;i++){
        for(int j=0;j<w;j++){
            int sum=0;
            for(di=-1;di<=1;di++){
                for(dj=-1;dj<=1;dj++){
                    x=dj+j;
                    y=di+i;
                    sum+=src.at<float>(y,x)*ky[di+1][dj+1];

                }
            }
            gradY.at<float>(i,j)=sum;
        }
    }
    
    for(int y=0;y<h;x++){
        for(int x=0;x<w;x++){
            float gx=gradX.at<float>(y,x);
            float gy=gradY.at<float>(y,x);

            magnitude.at<float>(y,x)=sqrt(gx*gx+gy*gy);
            angle.at<float>(y,x)=atan2(gy,gx);
        }
    }
}
Mat doubleThresholed(const Mat& nms,int highthresh,int lowthresh){
    Mat strong=Mat::Zero(nums.size(),CV_8UC1);
    Mat weak=Mat::Zero(nums.size(),CV_8UC1);
    int h=nums.rows();
    int w=nums.cols();
    for(int i=0;i<h;i++){
        for(int j=0;j<w;j++){
            if(nms.at<float>(i,j)>=highthresh) {
                strong.at<uchar>(i,j)=255;
            }
            else if(nms.at<flaot>(i,j)>=lowthresh) weak.at<uchar>(i,j)=255;
        }
    }
    stack<Point> stk;
    for(int i=0;i<h;i++){
        for(int j=0;j<w;j++){
            if(strong.at<uchar>(i,j)=255) stk.push(Point(i,j));
        }
    }
    while(!stk.empty()){
        Point cur=stk.top();
        stk.pop();
        for(int i=-1;i<=1;i++){
            for(int j=-1;j<1;j++){
                int x=p.x+j;
                int y=p.y+i;
                if(weak.at<uhar>(y,x)==255){
                    weak.at<uchar>(y,x)=0;
                    waak.at<uchar>(y,x)=255;
                    stk.push(Point(y,x));
                }
            }
        }
    }
    return strong;



}
void GuassianFilter(const Mat& src,Mat& blur,int sigma,int ksize){
    int h=src.rows;
    int w=src.cols;
    vector<float> kernel(ksize);
    int radius=ksize%2
    for(int i=0;i<kszie;i++){
        int x=i-radius;
        kernel[i]=exp(-x*x/(2*sigma*sigma));

    }
    for(int i=0;i<h;i+=){
        for(int j=0;j<w;j++){
            float sum=0;
            for(int dj=-radius;dj<=radius;dj++){
                int x=j+dj;
                if(x<0||x>=w) continue;
                sum+=src.at<flaot>(i,x)*kernel[dj+radius];
                
            }
            blur.at<float>(i,j)=sum;
        }
    }
     for(int i=0;i<h;i+=){
        for(int j=0;j<w;j++){
            float sum=0;
            for(int di=-radius;di<=radius;di++){
                int y=i+di;
                if(y<0||y>=h) continue;
                sum+=src.at<flaot>(y,j)*kernel[di+radius];
                
            }
            blur.at<float>(i,j)=sum;
        }
    }
}
void soble(const Mat& blur,Mat& magnitud,Mat & angle){
    int h=blur.rows();
    int w=blur.cols();
    GradX=Mat::Zero(blur.size(),blur.type());
    GradY=Mat::Zero(blur.size(),blur.type());
    int kx[3][3]={{-1,0,1},{-2,0,2},{-1,0,1}};
    int ky[3][3]=kx.t();
}